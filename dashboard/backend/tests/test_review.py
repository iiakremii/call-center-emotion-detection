"""Unit tests for the 'à examiner' verdict logic — the rules that decide which calls a supervisor
sees. Run from dashboard/backend:  ..\\..\\venv\\Scripts\\python.exe -m pytest

No DB needed: analytics functions take plain report/segment objects, faked here with SimpleNamespace.
The review threshold uses the in-memory default (30%) since the settings cache isn't loaded from DB.
"""
from types import SimpleNamespace

import numpy as np

from app import analytics, audio_dynamics


def _report(neg=0, neu=0, pos=0, dominant="Neutral", complaint=False, avg_stress=0.0):
    return SimpleNamespace(
        summary_json={
            "emotion_counts": {"Negative": neg, "Neutral": neu, "Positive": pos},
            "dominant_emotion": dominant,
            "avg_stress": avg_stress,
        },
        complaint_json={"is_complaint": complaint, "count": 2 if complaint else 0},
    )


def test_dominant_negative_is_flagged():
    r = _report(neg=20, neu=5, dominant="Negative")
    assert analytics.is_review(r)
    assert "négative" in analytics.review_reason(r).lower()


def test_high_negative_share_is_flagged():
    r = _report(neg=4, neu=6, dominant="Neutral")          # 40% negative
    assert analytics.is_review(r)
    assert "%" in analytics.review_reason(r)


def test_calm_complaint_is_not_flagged():
    # The call #6 case: neutral, 0% negative, a complaint — must NOT be flagged on its own.
    r = _report(neg=0, neu=30, dominant="Neutral", complaint=True)
    assert not analytics.is_review(r)
    assert analytics.review_reason(r) is None


def test_complaint_with_negativity_is_flagged():
    r = _report(neg=3, neu=15, dominant="Neutral", complaint=True)   # ~17% negative + complaint
    assert analytics.is_review(r)
    assert "clamation" in analytics.review_reason(r)


def test_small_negativity_complaint_is_not_flagged():
    r = _report(neg=1, neu=24, dominant="Neutral", complaint=True)   # 4% < 10% floor
    assert not analytics.is_review(r)


def test_positive_call_is_not_flagged():
    r = _report(pos=10, neu=5, dominant="Positive")
    assert not analytics.is_review(r)


def test_none_report():
    assert analytics.is_review(None) is False
    assert analytics.review_reason(None) is None


def _factor(report, label):
    return next(f for f in analytics.verdict_factors(report) if f["label"] == label)


def test_verdict_factors_flag_dominant_negative():
    r = _report(neg=20, neu=5, dominant="Negative")
    assert _factor(r, "Émotion globale")["contributes"]
    assert _factor(r, "Émotion globale")["value"] == "Negative"


def test_verdict_factors_high_negative_share_contributes():
    r = _report(neg=4, neu=6, dominant="Neutral")            # 40% ≥ 30% threshold
    f = _factor(r, "Segments négatifs")
    assert f["contributes"] and f["value"] == "40%"


def test_verdict_factors_calm_complaint_not_retained():
    # Complaint present but call is calm → réclamation factor must NOT count toward the verdict.
    r = _report(neg=0, neu=30, dominant="Neutral", complaint=True)
    f = _factor(r, "Réclamation")
    assert f["value"] == "Oui" and not f["contributes"]


def test_verdict_factors_complaint_with_negativity_contributes():
    r = _report(neg=3, neu=15, dominant="Neutral", complaint=True)   # ~17% negative + complaint
    assert _factor(r, "Réclamation")["contributes"]


def test_verdict_factors_none_report_is_empty():
    assert analytics.verdict_factors(None) == []


def test_critical_moments_selects_negative_tense_or_complaint():
    segs = [
        SimpleNamespace(emotion="Negative", prosody_json={"stress_score": 0.7}, complaint_score=0.2,
                        start_ts=10, text="x", xai_justification=None, fine_emotion=None),
        SimpleNamespace(emotion="Neutral", prosody_json={"stress_score": 0.9}, complaint_score=0.9,
                        start_ts=20, text="y", xai_justification=None, fine_emotion=None),   # neutral → excluded
        SimpleNamespace(emotion="Negative", prosody_json={"stress_score": 0.1}, complaint_score=0.6,
                        start_ts=5, text="z", xai_justification=None, fine_emotion=None),     # complaint ≥ .5
    ]
    m = analytics.critical_moments(segs)
    assert len(m) == 2
    assert m[0]["t"] == 5                  # sorted by time
    assert m[1]["reason"] == "Tension élevée"


# ── derived per-call signals (arousal/valence, dynamics, category, terms) ──
def _seg(emotion=None, stress=0.0, rate=None, start=0, text=""):
    return SimpleNamespace(emotion=emotion, start_ts=start, text=text, complaint_score=0.0,
                           prosody_json={"stress_score": stress, "speaking_rate": rate})


def test_arousal_valence_means_and_quadrant():
    segs = [_seg("Negative", stress=0.8, start=0), _seg("Negative", stress=0.6, start=10),
            _seg(None, stress=0.0, start=20)]            # silent window → ignored
    av = analytics.arousal_valence(segs)
    assert len(av["points"]) == 2
    assert av["valence_mean"] == -1.0 and av["arousal_mean"] == 0.7
    assert "négatif" in av["quadrant"].lower()


def test_arousal_valence_empty():
    av = analytics.arousal_valence([_seg(None), _seg(None)])
    assert av["points"] == [] and av["quadrant"] is None


def test_conversation_dynamics_talk_ratio_and_pace():
    segs = [_seg("Negative", rate=3.0), _seg("Neutral", rate=2.0), _seg(None), _seg(None)]
    d = analytics.conversation_dynamics(segs)
    assert d["total_windows"] == 4 and d["speech_windows"] == 2 and d["silent_windows"] == 2
    assert d["talk_ratio"] == 0.5 and d["avg_speaking_rate"] == 2.5


def test_call_category_picks_dominant_theme():
    segs = [_seg("Negative", text="probleme de facture et paiement"), _seg("Neutral", text="facture")]
    cat = analytics.call_category(segs)
    assert cat["label"] == "Facturation" and cat["hits"] >= 2


def test_call_category_uncategorized():
    cat = analytics.call_category([_seg("Neutral", text="bonjour ça va")])
    assert cat["hits"] == 0 and "non catégoris" in cat["label"].lower()


def test_distinctive_terms_needs_two_docs():
    assert analytics.distinctive_terms(["un seul document"]) == []


def test_distinctive_terms_structure():
    terms = analytics.distinctive_terms(
        ["facture facture paiement", "internet réseau lent", "facture erreur paiement"], top_n=5)
    assert isinstance(terms, list)
    assert all("term" in t and "weight" in t for t in terms)   # [] is fine if sklearn absent


# ── two-channel speaker dynamics (Level 1: agent + client) ──
def test_speaker_metrics_talkshare_and_latency():
    sr = 8000
    client = np.zeros(sr * 2, dtype=np.float32)
    client[:sr] = 5000.0                      # client speaks 0–1s
    agent = np.zeros(sr * 2, dtype=np.float32)
    agent[int(1.3 * sr):] = 5000.0            # agent speaks 1.3–2s (after a ~0.3s gap)
    m = audio_dynamics._metrics_from_channels(client, agent, sr)
    assert m["stereo"] is True
    assert 40 <= m["client_talk_pct"] <= 60   # ~1s of 2s
    assert 28 <= m["agent_talk_pct"] <= 42    # ~0.7s of 2s
    assert m["overtalk_pct"] == 0
    assert m["agent_response_latency_s"] is not None
    assert 0.2 <= m["agent_response_latency_s"] <= 0.5


def test_speaker_metrics_overtalk_detected():
    sr = 8000
    client = np.full(sr, 5000.0, dtype=np.float32)   # both talk the whole 1s
    agent = np.full(sr, 5000.0, dtype=np.float32)
    m = audio_dynamics._metrics_from_channels(client, agent, sr)
    assert m["overtalk_pct"] >= 90


def test_speaker_metrics_empty():
    m = audio_dynamics._metrics_from_channels(np.zeros(0, np.float32), np.zeros(0, np.float32), 8000)
    assert m["stereo"] is True and m["agent_response_latency_s"] is None
