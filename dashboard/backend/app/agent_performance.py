"""Objective agent performance scorecard — a 0–100 composite over MEASURED signals only.

Honest-numbers stance: no LLM judgment of agents, no invented metrics. Every factor is a
signal the dashboard already measures (client emotion, review verdicts, stereo VAD dynamics,
supervisor feedback), each shown with its weight, the value it took, and the number of calls
it was computed from. Factors with no data are marked available=False and EXCLUDED, with the
remaining weights renormalized — never silently zero-filled. Labelled in the UI as
"indicateur heuristique — non validé": the weights are design choices, not learned.
"""
import datetime

from . import models, analytics, audio_dynamics

# Latency: ≤ _LAT_BEST s → 1.0, ≥ _LAT_WORST s → 0.0 (linear between).
_LAT_BEST, _LAT_WORST = 0.5, 4.0
_OVERTALK_WORST = 20.0     # % of the call both speak at once that scores 0
_MIN_DEESC_SEGMENTS = 6    # calls shorter than this (speech segments) can't show a trajectory
_LOW_CONFIDENCE_CALLS = 5


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _valences(segments) -> list[float]:
    return [analytics._EMO_VALENCE[s.emotion] for s in segments
            if s.emotion in analytics._EMO_VALENCE]


def _deescalation_delta(segments) -> float | None:
    """Client-emotion trajectory: mean valence of the last 3 speech segments minus the first 3.
    Positive = the client left the call in a better state than they entered it."""
    v = _valences(segments)
    if len(v) < _MIN_DEESC_SEGMENTS:
        return None
    return sum(v[-3:]) / 3 - sum(v[:3]) / 3


def _factor(key, label, weight, good, value, detail, n):
    available = good is not None
    return {
        "key": key, "label": label, "weight": weight,
        "good": round(good, 3) if available else None,
        "value": value if available else "—",
        "detail": detail, "available": available, "n": n,
    }


def compute_factors(db, calls, *, compute_audio: bool = False) -> list[dict]:
    """The seven factors over one agent's calls. compute_audio=True may decode uncached stereo
    files (only acceptable on the single-agent endpoint, never in a list loop)."""
    analyzed = [c for c in calls if c.status == "analyzed" and c.report]
    n = len(analyzed)

    # Client tone + review + complaint (from stored reports).
    negs = [analytics.neg_pct(analytics._counts(c.report)) for c in analyzed]
    avg_neg = sum(negs) / n if n else None
    reviews = [c for c in analyzed if analytics.is_review(c.report)]
    review_rate = len(reviews) / n if n else None
    complaints = sum(1 for c in analyzed
                     if (c.report.complaint_json or {}).get("is_complaint"))
    complaint_rate = complaints / n if n else None

    # De-escalation (client emotion start → end), on calls long enough to have a trajectory.
    deltas = [d for d in (_deescalation_delta(c.segments) for c in analyzed) if d is not None]
    mean_delta = sum(deltas) / len(deltas) if deltas else None

    # Stereo dynamics (cached VAD metrics — objective).
    latencies, overtalks = [], []
    for c in analyzed:
        dyn = audio_dynamics.cached_stereo_dynamics(c, compute=compute_audio) or {}
        if not dyn.get("stereo"):
            continue
        if dyn.get("agent_response_latency_s") is not None:
            latencies.append(float(dyn["agent_response_latency_s"]))
        if dyn.get("overtalk_pct") is not None:
            overtalks.append(float(dyn["overtalk_pct"]))
    avg_lat = sum(latencies) / len(latencies) if latencies else None
    avg_ot = sum(overtalks) / len(overtalks) if overtalks else None

    # Supervisor feedback on this agent's flagged calls: how often the flag was confirmed real.
    fb = {f.call_id: f for f in db.query(models.Feedback)
                                  .filter(models.Feedback.call_id.in_([c.id for c in reviews]))
                                  .all()} if reviews else {}
    confirmed_rate = (sum(1 for f in fb.values() if f.verdict == "correct") / len(fb)
                      if fb else None)

    return [
        _factor("tone", "Ton client (segments négatifs)", 25,
                (1 - avg_neg) if avg_neg is not None else None,
                f"{round(100 * avg_neg)}% nég. en moyenne" if avg_neg is not None else None,
                "Part moyenne de segments négatifs chez les clients de cet agent", n),
        _factor("review", "Appels à examiner", 20,
                (1 - review_rate) if review_rate is not None else None,
                f"{len(reviews)}/{n} appels" if review_rate is not None else None,
                "Part des appels de l'agent signalés « à examiner »", n),
        _factor("deescalation", "Désescalade (début → fin)", 20,
                _clamp(0.5 + mean_delta) if mean_delta is not None else None,
                f"{mean_delta:+.2f} valence" if mean_delta is not None else None,
                f"Évolution de l'émotion client au fil de l'appel (appels ≥ {_MIN_DEESC_SEGMENTS} segments)",
                len(deltas)),
        _factor("complaint", "Taux de réclamations", 10,
                (1 - complaint_rate) if complaint_rate is not None else None,
                f"{complaints}/{n} appels" if complaint_rate is not None else None,
                "Part des appels contenant une réclamation détectée", n),
        _factor("latency", "Réactivité (latence de réponse)", 10,
                _clamp((_LAT_WORST - avg_lat) / (_LAT_WORST - _LAT_BEST))
                if avg_lat is not None else None,
                f"{avg_lat:.1f} s" if avg_lat is not None else None,
                f"Délai moyen de réponse de l'agent (≤{_LAT_BEST}s → 100, ≥{_LAT_WORST}s → 0) — audio stéréo requis",
                len(latencies)),
        _factor("overtalk", "Chevauchement de parole", 10,
                _clamp(1 - avg_ot / _OVERTALK_WORST) if avg_ot is not None else None,
                f"{avg_ot:.0f}%" if avg_ot is not None else None,
                "Part de l'appel où agent et client parlent en même temps — audio stéréo requis",
                len(overtalks)),
        _factor("feedback", "Signalements confirmés (superviseur)", 5,
                (1 - confirmed_rate) if confirmed_rate is not None else None,
                f"{sum(1 for f in fb.values() if f.verdict == 'correct')}/{len(fb)} confirmés"
                if confirmed_rate is not None else None,
                "Part des appels signalés que le superviseur a confirmés problématiques", len(fb)),
    ]


def composite_score(factors) -> int | None:
    """Weighted mean over AVAILABLE factors only (weights renormalized), scaled to 0–100."""
    avail = [f for f in factors if f["available"]]
    total_w = sum(f["weight"] for f in avail)
    if not total_w:
        return None
    return round(100 * sum(f["weight"] * f["good"] for f in avail) / total_w)


def scorecard(db, calls, *, compute_audio: bool = False) -> dict:
    factors = compute_factors(db, calls, compute_audio=compute_audio)
    analyzed = sum(1 for c in calls if c.status == "analyzed" and c.report)
    return {
        "score": composite_score(factors),
        "confidence": "faible" if analyzed < _LOW_CONFIDENCE_CALLS else "normale",
        "analyzed": analyzed,
        "factors": factors,
    }


def trend(db, calls) -> list[dict]:
    """The composite recomputed per ISO week (per month if the data spans few weeks) —
    cache-only for the audio factors, so this never decodes files."""
    analyzed = [c for c in calls if c.status == "analyzed" and c.report and c.started_at]
    if not analyzed:
        return []
    weeks = {c.started_at.isocalendar()[:2] for c in analyzed}
    monthly = len(weeks) < 2

    buckets: dict[str, list] = {}
    for c in analyzed:
        if monthly:
            key = f"{c.started_at.year}-{c.started_at.month:02d}"
        else:
            y, w, _ = c.started_at.isocalendar()
            key = f"{y}-S{w:02d}"
        buckets.setdefault(key, []).append(c)

    out = []
    for key in sorted(buckets):
        rows = buckets[key]
        score = composite_score(compute_factors(db, rows, compute_audio=False))
        out.append({"period": key, "score": score, "calls": len(rows)})
    return out
