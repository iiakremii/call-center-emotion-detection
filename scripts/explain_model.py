"""
explain_model.py — explainability of the PIPELINE (not the dataset), with metrics.

Produces a faithful, quantitative account of the deployed fusion model:
  1. Feature importance (Gini) from the trained RandomForest, grouped by signal family
     → "the model leans X% on acoustic, Y% on text, …".
  2. A freshly-computed cumulative ABLATION (honest leave-one-call-out κ as each stage is
     added: text → +NLI → +prosody → +eGeMAPS) → "each component adds Δκ".
  3. The leave-one-call-out CONFUSION matrix + per-class recall/precision → "where it fails".

Writes everything to outputs/explainability.json (served by the dashboard), and prints a summary.

Usage:  python scripts/explain_model.py
"""
import os, sys, json, warnings
import numpy as np
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

# Windows console is cp1252 by default → printing κ/Δ/é crashes. Force UTF-8.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import joblib
from fusion_features import FEATURE_NAMES, LABELS
from train_fusion import build_dataset

MODEL_PATH = os.path.join(ROOT, "models", "fusion_rf.joblib")
OUT_PATH = os.path.join(ROOT, "outputs", "explainability.json")

# Signal families: (key, French label, feature indices in FEATURE_NAMES)
FAMILIES = [
    ("text", "Texte (TuniBERT)", list(range(0, 4))),
    ("nli", "Réclamation (NLI)", [4]),
    ("prosody", "Prosodie", list(range(5, 12))),
    ("egemaps", "Acoustique (eGeMAPS)", list(range(12, 100))),
]
# Cumulative ablation stages: (French label, feature indices)
STAGES = [
    ("Texte seul", list(range(0, 4))),
    ("+ Réclamation (NLI)", list(range(0, 5))),
    ("+ Prosodie", list(range(0, 12))),
    ("+ Acoustique (eGeMAPS) — complet", list(range(0, 100))),
]


def _family_of(idx):
    for key, label, idxs in FAMILIES:
        if idx in idxs:
            return key, label
    return "other", "Autre"


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.metrics import cohen_kappa_score, accuracy_score, confusion_matrix

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    feat_names = bundle.get("feature_names", FEATURE_NAMES)
    imp = np.asarray(model.feature_importances_, dtype=float)

    # ── 1. feature importance grouped by family (Gini, from the trained model) ──
    fam_imp = {key: 0.0 for key, _, _ in FAMILIES}
    for i, w in enumerate(imp):
        key, _ = _family_of(i)
        fam_imp[key] = fam_imp.get(key, 0.0) + float(w)
    total = sum(fam_imp.values()) or 1.0
    family_importance = [
        {"family": key, "label": label, "pct": round(100 * fam_imp[key] / total, 1),
         "n_features": len(idxs)}
        for key, label, idxs in FAMILIES
    ]
    family_importance.sort(key=lambda d: -d["pct"])

    order = np.argsort(imp)[::-1][:12]
    top_features = [
        {"name": feat_names[i], "family": _family_of(i)[1],
         "importance": round(float(imp[i]) / total, 4)}
        for i in order
    ]

    # ── 2. cumulative ablation (fresh leave-one-call-out κ) ──
    print("Building dataset for ablation…")
    X, y, groups, used = build_dataset()
    print(f"  {len(y)} segments · {len(set(groups))} calls\n")

    def loco_predict(cols):
        clf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0)
        return cross_val_predict(clf, X[:, cols], y, groups=groups, cv=LeaveOneGroupOut())

    ablation, prev = [], 0.0
    full_pred = None
    for label, cols in STAGES:
        yp = loco_predict(cols)
        k = float(cohen_kappa_score(y, yp))
        ablation.append({"stage": label, "n_features": len(cols),
                         "kappa": round(k, 4), "delta": round(k - prev, 4)})
        print(f"  {label:<38} κ = {k:.4f}  (Δ {k - prev:+.4f})")
        prev = k
        full_pred = yp   # last stage = full model

    # ── 3. confusion + per-class (from the full-model LOCO predictions) ──
    cm = confusion_matrix(y, full_pred, labels=LABELS)
    per_class = []
    for i, lbl in enumerate(LABELS):
        tp = cm[i, i]
        support = cm[i, :].sum()
        pred_pos = cm[:, i].sum()
        recall = tp / support if support else 0.0
        precision = tp / pred_pos if pred_pos else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        per_class.append({"label": lbl, "recall": round(float(recall), 3),
                          "precision": round(float(precision), 3), "f1": round(float(f1), 3),
                          "support": int(support)})

    out = {
        "trained_at": bundle.get("trained_at"),
        "n_samples": int(len(y)),
        "n_calls": int(len(set(groups))),
        # Headline κ = freshly recomputed on the current reports, so it matches the ablation +
        # confusion below (all from the same full-model LOCO predictions). The deployed model's
        # training-time κ is kept separately for reference.
        "loco_kappa": round(float(cohen_kappa_score(y, full_pred)), 4),
        "deployed_kappa": bundle.get("cv_kappa_loco"),
        "accuracy": round(float(accuracy_score(y, full_pred)), 3),
        "family_importance": family_importance,
        "top_features": top_features,
        "ablation": ablation,
        "confusion": {"labels": LABELS, "matrix": cm.tolist()},
        "per_class": per_class,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    json.dump(out, open(OUT_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    print("\nFamily importance (Gini):")
    for f in family_importance:
        print(f"  {f['label']:<24} {f['pct']:>5.1f}%  ({f['n_features']} feat.)")
    print(f"\nWrote → {OUT_PATH}")


if __name__ == "__main__":
    main()
