"""Shared analysis helpers — all derived from real DB rows:

  * is_review()        — the "à examiner" rule, using the configurable threshold (Paramètres).
  * compute_analytics() — the aggregations behind the Analyses page (trends, per-agent,
                          complaint rate, keyword themes).
"""
import datetime

from . import models, app_settings

_CLASSES = ("Negative", "Neutral", "Positive")

# Keyword lexicon for the "thèmes récurrents" panel. Deliberately APPROXIMATE: matched against
# the (unreliable) ASR transcript, FR + Tunisian darija. Shown clearly labelled as such.
THEME_KEYWORDS = {
    "Facturation": ["factur", "paiement", "payer", "dinar", "فاتورة", "خلاص", "فلوس", "دفع"],
    "Internet / réseau": ["internet", "réseau", "connexion", "débit", "wifi", "ouifi",
                           "أنترنت", "انترنت", "ريزو", "كونيكسيون"],
    "Modem / matériel": ["modem", "routeur", "matériel", "مودام", "موديم", "روتور"],
    "Dérangement / panne": ["dérang", "panne", "coupure", "lent", "مشكل", "مشكلة", "قطع",
                            "ما يخدمش", "ماياخدمش", "بطيء", "تعطل"],
    "Résiliation": ["résili", "annul", "إلغاء", "فسخ", "نحب نقطع"],
}


# Coarse emotion → valence axis (−1 négatif … +1 positif) for the arousal/valence plane.
_EMO_VALENCE = {"Negative": -1.0, "Neutral": 0.0, "Positive": 1.0}

# Light stop-list so the TF-IDF "termes distinctifs" panel surfaces signal, not filler.
_TERM_STOPWORDS = {
    # FR
    "les", "des", "une", "un", "la", "le", "et", "est", "que", "qui", "pas", "pour", "dans",
    "avec", "sur", "vous", "nous", "ils", "elle", "mais", "ou", "au", "aux", "du", "de", "ce",
    "cette", "oui", "non", "moi", "toi", "son", "ses", "par", "plus", "tout",
    # darija fillers / function words
    "والله", "يعني", "اه", "ايه", "اي", "هاو", "هكا", "باهي", "موش", "ماشي", "راو", "راهو",
    "كان", "في", "على", "من", "انا", "انت", "هوما", "تو", "برك", "ولا", "هذا", "هاذي",
}


def _counts(report) -> dict:
    return (report.summary_json or {}).get("emotion_counts") or {} if report else {}


def neg_pct(counts: dict) -> float:
    active = sum(counts.get(k, 0) for k in _CLASSES)
    return (counts.get("Negative", 0) / active) if active else 0.0


def pos_pct(counts: dict) -> float:
    active = sum(counts.get(k, 0) for k in _CLASSES)
    return (counts.get("Positive", 0) / active) if active else 0.0


# A complaint only counts toward "à examiner" if at least this share of segments are negative.
# (avg_stress is NOT used — on this data it sits ~0.5 for every call, calm or not, so it can't
# distinguish a calm complaint from a tense one. % negative segments is the real signal.)
_COMPLAINT_NEG_FLOOR = 0.10


def _has_some_negativity(report) -> bool:
    """At least *some* negative emotion in the call. Gates the complaint trigger so a perfectly
    calm mention of an issue (0–few negative segments) isn't flagged on its own."""
    return neg_pct(_counts(report)) >= _COMPLAINT_NEG_FLOOR


def is_review(report) -> bool:
    """A call is 'à examiner' if it is clearly negative (dominant Négatif, or ≥ threshold% of
    segments negative), OR it contains a complaint that comes WITH some negativity/tension.
    A réclamation stated in a fully calm call is NOT flagged on its own."""
    if not report:
        return False
    s = report.summary_json or {}
    c = report.complaint_json or {}
    if s.get("dominant_emotion") == "Negative" or neg_pct(_counts(report)) >= app_settings.review_neg_threshold() / 100:
        return True
    return bool(c.get("is_complaint")) and _has_some_negativity(report)


def review_reason(report) -> str | None:
    """A short French explanation of WHY a call is 'à examiner' (or None if it isn't). Surfaced
    in the UI so the verdict explains itself instead of being a mystery badge."""
    if not report or not is_review(report):
        return None
    s = report.summary_json or {}
    c = report.complaint_json or {}
    np = round(100 * neg_pct(_counts(report)))
    if s.get("dominant_emotion") == "Negative":
        return "Émotion globale négative"
    if neg_pct(_counts(report)) >= app_settings.review_neg_threshold() / 100:
        return f"{np}% de segments négatifs"
    if c.get("is_complaint") and _has_some_negativity(report):
        return f"Réclamation + {np}% négatif"
    return "À examiner"


def verdict_factors(report) -> list[dict]:
    """The measured factors behind the 'à examiner' verdict for THIS call, each marked whether it
    actually contributed. Faithful to is_review(): the call-level verdict is a heuristic over these
    signals (NOT the per-segment RandomForest), so we surface exactly those inputs — no invented
    per-feature attributions."""
    if not report:
        return []
    s = report.summary_json or {}
    c = report.complaint_json or {}
    np_ratio = neg_pct(_counts(report))
    np = round(100 * np_ratio)
    thr = app_settings.review_neg_threshold()
    dominant = s.get("dominant_emotion")
    is_compl = bool(c.get("is_complaint"))
    compl_with_neg = is_compl and _has_some_negativity(report)

    factors = [
        {
            "label": "Émotion globale",
            "value": dominant or "—",
            "contributes": dominant == "Negative",
            "detail": "Émotion dominante sur l'ensemble des segments",
        },
        {
            "label": "Segments négatifs",
            "value": f"{np}%",
            "contributes": np_ratio >= thr / 100,
            "detail": f"Seuil « à examiner » : ≥ {thr}%",
        },
    ]
    if is_compl:
        cdetail = ("Réclamation accompagnée de tension/négativité"
                   if compl_with_neg
                   else "Réclamation détectée, mais appel globalement calme → non retenue")
    else:
        cdetail = "Aucune réclamation détectée"
    factors.append({
        "label": "Réclamation",
        "value": "Oui" if is_compl else "Non",
        "contributes": compl_with_neg,
        "detail": cdetail,
    })
    return factors


def call_severity(report) -> float:
    """A single 0–1.75 score to rank review-worthy calls (worst first) in the queue.
    Blends % negative + a complaint bump + average tonal stress."""
    if not report:
        return 0.0
    s = report.summary_json or {}
    c = report.complaint_json or {}
    return (neg_pct(_counts(report))
            + (0.25 if c.get("is_complaint") else 0.0)
            + 0.5 * float(s.get("avg_stress") or 0.0))


def critical_moments(segments) -> list[dict]:
    """Negative segments that are tense or a complaint — the moments worth re-listening to.
    Mirrors the frontend rule (emotion Negative AND stress ≥ 0.5 or complaint ≥ 0.5), derived
    from the VALIDATED signals, not the unreliable transcript."""
    out = []
    for s in segments:
        if s.emotion != "Negative":
            continue
        stress = float((s.prosody_json or {}).get("stress_score") or 0.0)
        complaint = float(s.complaint_score or 0.0)
        if complaint < 0.5 and stress < 0.5:
            continue
        out.append({
            "t": s.start_ts or 0.0,
            "stress": round(stress, 2),
            "complaint": round(complaint, 2),
            "reason": "Réclamation" if complaint >= 0.5 else "Tension élevée",
            "fine_emotion": s.fine_emotion,
            "xai": s.xai_justification,
            "text": s.text,
        })
    out.sort(key=lambda m: m["t"])
    return out


# ── derived per-call signals (computed from stored segments — no model re-run) ───────
def categorize_text(text: str) -> dict:
    """Best-matching call type for a transcript, by keyword hits (FR + darija). Approximate —
    the ASR text is imperfect — but enough to tag the dominant reason for the call."""
    t = (text or "").lower()
    best, best_n = None, 0
    for theme, kws in THEME_KEYWORDS.items():
        n = sum(t.count(kw) for kw in kws)
        if n > best_n:
            best, best_n = theme, n
    return {"label": best or "Autre / non catégorisé", "hits": best_n}


def call_category(segments) -> dict:
    return categorize_text(" ".join((getattr(s, "text", "") or "") for s in segments))


def _seg_stress(s) -> float:
    return float((getattr(s, "prosody_json", None) or {}).get("stress_score") or 0.0)


def _quadrant(arousal: float, valence: float) -> str:
    tense = arousal >= 0.5
    if valence < -0.15:
        return "Tendu / négatif" if tense else "Calme / négatif (résignation)"
    if valence > 0.15:
        return "Énergique / positif" if tense else "Calme / positif"
    return "Tendu / neutre" if tense else "Calme / neutre"


def arousal_valence(segments) -> dict:
    """Dimensional view of emotion (the arousal–valence plane from affective computing):
      * arousal = the prosodic tonal-stress composite (0 calme → 1 tendu), already validated;
      * valence = the coarse emotion mapped to −1 (négatif) … +1 (positif).
    Returns per-segment points + the call-level mean, for the A/V quadrant plot."""
    pts = []
    for s in segments:
        emo = getattr(s, "emotion", None)
        if not emo or emo not in _EMO_VALENCE:   # skip silent/empty windows
            continue
        pts.append({
            "t": round(float(getattr(s, "start_ts", 0) or 0), 1),
            "arousal": round(min(1.0, max(0.0, _seg_stress(s))), 3),
            "valence": _EMO_VALENCE[emo],
            "emotion": emo,
        })
    if not pts:
        return {"points": [], "arousal_mean": None, "valence_mean": None, "quadrant": None}
    am = sum(p["arousal"] for p in pts) / len(pts)
    vm = sum(p["valence"] for p in pts) / len(pts)
    return {"points": pts, "arousal_mean": round(am, 3), "valence_mean": round(vm, 3),
            "quadrant": _quadrant(am, vm)}


def conversation_dynamics(segments) -> dict:
    """Talk vs silence and speaking pace, from the 10s analysis windows. A window counts as
    'parole' if it produced an emotion (non-silent); skipped/empty windows count as silence.
    Window-level (10s) granularity, single caller channel — approximate, labelled as such."""
    total = len(segments)
    speech = [s for s in segments if getattr(s, "emotion", None)]
    rates = [(getattr(s, "prosody_json", None) or {}).get("speaking_rate") for s in speech]
    rates = [float(r) for r in rates if r is not None]
    return {
        "total_windows": total,
        "speech_windows": len(speech),
        "silent_windows": total - len(speech),
        "talk_ratio": round(len(speech) / total, 3) if total else None,
        "avg_speaking_rate": round(sum(rates) / len(rates), 2) if rates else None,
    }


def distinctive_terms(texts, top_n: int = 12) -> list[dict]:
    """Top distinctive terms/bigrams across the analyzed transcripts (TF-IDF). Discovers themes
    beyond the fixed keyword lexicon. CPU-only (scikit-learn, already a dependency); degrades to []
    if unavailable or there's too little text. Honest note: TF-IDF over imperfect ASR, not neural."""
    docs = [t for t in (texts or []) if t and t.strip()]
    if len(docs) < 2:
        return []
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(token_pattern=r"(?u)\b\w{3,}\b", ngram_range=(1, 2),
                              max_features=400, stop_words=list(_TERM_STOPWORDS))
        matrix = vec.fit_transform(docs)
        scores = matrix.sum(axis=0).A1
        names = vec.get_feature_names_out()
    except Exception:
        return []
    order = sorted(range(len(names)), key=lambda i: scores[i], reverse=True)
    out = []
    for i in order:
        if scores[i] <= 0 or len(out) >= top_n:
            break
        out.append({"term": str(names[i]), "weight": round(float(scores[i]), 3)})
    return out


# A client calling back about the SAME problem within this window is a "repeat call" —
# escalated in the queue, and the key signal of the client-history feature.
REPEAT_WINDOW_DAYS = 14


def repeat_info(db, call) -> dict | None:
    """Is this call a repeat of an earlier call by the same contact about the same problem?
    Match = same context category (≠ "Autre") or a shared problem tag, within the window.
    Requires the call to be linked to a contact and context to exist — else None."""
    if call is None or not call.contact_id or not call.started_at:
        return None
    ctx = (call.report.context_json or {}) if call.report else {}
    cat = ctx.get("category")
    tags = {t for t in (ctx.get("tags") or [])}
    if not cat and not tags:
        return None
    window_start = call.started_at - datetime.timedelta(days=REPEAT_WINDOW_DAYS)
    prevs = (db.query(models.Call)
               .filter(models.Call.contact_id == call.contact_id,
                       models.Call.id != call.id,
                       models.Call.started_at < call.started_at,
                       models.Call.started_at >= window_start)
               .order_by(models.Call.started_at.desc())
               .all())
    for p in prevs:
        pctx = (p.report.context_json or {}) if p.report else {}
        if cat and cat != "Autre" and pctx.get("category") == cat:
            matched = f"catégorie : {cat}"
        else:
            common = tags & set(pctx.get("tags") or [])
            if not common:
                continue
            matched = f"tag : {sorted(common)[0]}"
        return {
            "is_repeat": True,
            "prev_call_id": p.id,
            "prev_started_at": p.started_at.isoformat() if p.started_at else None,
            "matched_on": matched,
        }
    return None


def compute_analytics(db) -> dict:
    calls = db.query(models.Call).all()
    analyzed = [c for c in calls if c.status == "analyzed" and c.report]

    # ── emotion trend by day ──
    by_day: dict[str, list] = {}
    for c in analyzed:
        day = (c.started_at or datetime.datetime.min).date().isoformat()
        counts = _counts(c.report)
        if sum(counts.get(k, 0) for k in _CLASSES):
            by_day.setdefault(day, []).append(counts)
    trend = []
    for day in sorted(by_day):
        rows = by_day[day]
        trend.append({
            "day": day,
            "calls": len(rows),
            "neg_pct": round(100 * sum(neg_pct(r) for r in rows) / len(rows)),
            "pos_pct": round(100 * sum(pos_pct(r) for r in rows) / len(rows)),
        })

    # ── per-agent breakdown (about the CUSTOMERS handled, not agent scoring) ──
    agents = {a.id: a for a in db.query(models.Agent).all()}
    per_agent = {aid: {"name": a.name, "total": 0, "analyzed": 0, "review": 0, "neg_sum": 0.0}
                 for aid, a in agents.items()}
    for c in calls:
        row = per_agent.get(c.agent_id)
        if not row:
            continue
        row["total"] += 1
        if c.status == "analyzed" and c.report:
            row["analyzed"] += 1
            row["neg_sum"] += neg_pct(_counts(c.report))
            if is_review(c.report):
                row["review"] += 1
    agent_rows = []
    for aid, r in per_agent.items():
        agent_rows.append({
            "agent_id": aid, "name": r["name"], "total": r["total"], "analyzed": r["analyzed"],
            "review": r["review"],
            "neg_pct": round(100 * r["neg_sum"] / r["analyzed"]) if r["analyzed"] else None,
        })
    agent_rows.sort(key=lambda x: (x["neg_pct"] is None, -(x["neg_pct"] or 0)))

    # ── complaint rate ──
    complaints = sum(1 for c in analyzed if (c.report.complaint_json or {}).get("is_complaint"))

    # ── keyword themes (approximate, from ASR transcripts) ──
    theme_counts = {t: 0 for t in THEME_KEYWORDS}
    for c in analyzed:
        text = " ".join((s.text or "") for s in c.segments).lower()
        if not text.strip():
            continue
        for theme, kws in THEME_KEYWORDS.items():
            if any(kw in text for kw in kws):
                theme_counts[theme] += 1
    themes = sorted(
        [{"theme": t, "calls": n} for t, n in theme_counts.items() if n > 0],
        key=lambda x: -x["calls"],
    )

    # ── call-type categories (dominant reason per call) ──
    # Prefer the stored LLM context category when present; fall back to keywords. The source
    # split is returned so the UI can label how many categories are LLM vs keyword-derived.
    cat_counts: dict[str, int] = {}
    cat_sources = {"llm": 0, "keywords": 0}
    for c in analyzed:
        ctx = c.report.context_json or {}
        lab = ctx.get("category")
        if lab:
            src = "llm" if str(ctx.get("method") or "").startswith("llm") else "keywords"
        else:
            lab, src = call_category(c.segments)["label"], "keywords"
        cat_counts[lab] = cat_counts.get(lab, 0) + 1
        cat_sources[src] += 1
    categories = sorted([{"category": k, "calls": n} for k, n in cat_counts.items()],
                        key=lambda x: -x["calls"])

    # ── distinctive terms across transcripts (TF-IDF, discovers themes beyond the lexicon) ──
    terms = distinctive_terms([" ".join((s.text or "") for s in c.segments) for c in analyzed])

    return {
        "trend": trend,
        "agents": agent_rows,
        "complaint": {"count": complaints, "analyzed": len(analyzed)},
        "themes": themes,
        "categories": categories,
        "category_sources": cat_sources,
        "terms": terms,
    }
