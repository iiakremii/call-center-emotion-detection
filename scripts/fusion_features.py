"""
fusion_features.py
SINGLE SOURCE OF TRUTH for the learned-fusion feature vector.

Both training (train_fusion.py, reading saved demo_report segments) and inference
(demo.py, live) call into here, so the model never sees different features at train
vs. run time. If you add/remove a feature, do it ONLY here and retrain.
"""

LABELS = ["Positive", "Neutral", "Negative"]

N_EGEMAPS = 88   # openSMILE eGeMAPSv02 functionals

FEATURE_NAMES = [
    "tuni_Positive", "tuni_Neutral", "tuni_Negative",   # one-hot of TuniBERT label (post-rules)
    "tunibert_confidence",
    "nli_score",
    "stress_score",
    "pitch_mean", "pitch_std", "energy_db_mean",
    "jitter", "speaking_rate", "voiced_ratio",
] + [f"egemaps_{i}" for i in range(N_EGEMAPS)]   # validated acoustic features (the real signal)
# NOTE: full TuniBERT class probabilities were tested as extra features and
# slightly HURT leave-one-call-out kappa (0.396 → 0.379 at 730 segments) — they
# overfit on this dataset size. Kept OUT of the model. The reports still store
# tunibert_probs for analysis, and build_features accepts `probs` for forward
# compatibility, but it is intentionally not appended to the vector.


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def build_features(tunibert_label, tunibert_confidence, nli_score, stress_score, prosody,
                   probs=None, egemaps=None):
    """Assemble the feature vector from raw signals (order matches FEATURE_NAMES).

    `prosody` is the dict produced by demo.extract_prosody (or the
    'prosody_features' block of a saved report segment).
    `probs` is the full TuniBERT class distribution (kept for forward-compat, NOT
    used — see FEATURE_NAMES note).
    `egemaps` is the 88-value eGeMAPSv02 acoustic vector for the window; missing →
    zeros (so old reports / failed extractions degrade gracefully).
    """
    prosody = prosody or {}
    onehot = [1.0 if tunibert_label == c else 0.0 for c in LABELS]
    base = onehot + [
        _f(tunibert_confidence),
        _f(nli_score),
        _f(stress_score),
        _f(prosody.get("pitch_mean")),
        _f(prosody.get("pitch_std")),
        _f(prosody.get("energy_db_mean")),
        _f(prosody.get("jitter")),
        _f(prosody.get("speaking_rate")),
        _f(prosody.get("voiced_ratio")),
    ]
    ege = list(egemaps) if egemaps else []
    ege = [_f(v) for v in ege][:N_EGEMAPS]
    ege += [0.0] * (N_EGEMAPS - len(ege))   # pad/truncate to fixed width
    return base + ege


def features_from_report_segment(seg):
    """Extract the feature vector from a saved demo_report.json segment (training)."""
    return build_features(
        seg.get("tunibert_label", "N/A"),
        seg.get("tunibert_confidence"),
        seg.get("nli_complaint_score"),
        seg.get("stress_score"),
        seg.get("prosody_features", {}),
        probs=seg.get("tunibert_probs", {}),
        egemaps=seg.get("egemaps", []),
    )
