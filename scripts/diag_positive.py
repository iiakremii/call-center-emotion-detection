"""
diag_positive.py — Is the Positive class truly unpredictable, or just under-confident?

The deployed model never OUTPUTS 'Positive' (recall 0.000). Two very different causes:
  (a) the signal is absent  -> P(Positive) stays near the base rate for true Positives;
  (b) the signal exists but never wins the argmax -> P(Positive) is systematically
      HIGHER on true Positives, and a lower decision threshold would recover recall.

This script measures which one it is, honestly, with leave-one-call-out probabilities
(no test-set tuning: the threshold sweep is reported as a diagnostic, not as a chosen
operating point). Read-only — it never touches models/fusion_rf.joblib.

Usage: python scripts/diag_positive.py
"""
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from train_fusion import build_dataset  # noqa: E402
from fusion_features import LABELS  # noqa: E402


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    # Must match train_fusion.main() exactly, or this diagnoses a different model.
    def clf_factory():
        return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                      random_state=0)

    X, y, groups, used = build_dataset()
    print(f"n = {len(y)} segments · {len(set(groups))} calls")
    print(f"label distribution: {dict(zip(*np.unique(y, return_counts=True)))}\n")

    logo = LeaveOneGroupOut()
    proba = cross_val_predict(clf_factory(), X, y, groups=groups, cv=logo,
                              method="predict_proba", n_jobs=1)
    classes = np.array(sorted(LABELS)) if False else None
    # cross_val_predict orders columns by np.unique(y)
    cols = np.unique(y)
    pi = list(cols).index("Positive")
    p_pos = proba[:, pi]

    is_pos = (y == "Positive")
    print("P(Positive) — leave-one-call-out, per TRUE class")
    for cls in cols:
        m = (y == cls)
        print(f"  {cls:<9} n={m.sum():>4}  mean={p_pos[m].mean():.3f}  "
              f"median={np.median(p_pos[m]):.3f}  max={p_pos[m].max():.3f}")

    # Does the model rank true Positives above the rest at all? (AUC, chance = 0.5)
    from sklearn.metrics import roc_auc_score, average_precision_score
    auc = roc_auc_score(is_pos.astype(int), p_pos)
    ap = average_precision_score(is_pos.astype(int), p_pos)
    base = is_pos.mean()
    print(f"\nRanking quality for Positive-vs-rest:")
    print(f"  ROC-AUC = {auc:.3f}   (0.5 = chance)")
    print(f"  Avg precision = {ap:.3f}   (base rate = {base:.3f})")

    argmax_pred = cols[proba.argmax(axis=1)]
    print(f"  times 'Positive' wins the argmax: {(argmax_pred == 'Positive').sum()} / {len(y)}")

    # What WOULD a lower threshold buy? (diagnostic only — not a chosen operating point)
    print("\nIf we predicted Positive whenever P(Positive) >= t (diagnostic sweep):")
    print("   t      recall   precision   n_predicted")
    for t in (0.50, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15):
        pred = p_pos >= t
        n_pred = int(pred.sum())
        if n_pred == 0:
            print(f"  {t:.2f}    0.000       —            0")
            continue
        rec = (pred & is_pos).sum() / is_pos.sum()
        prec = (pred & is_pos).sum() / n_pred
        print(f"  {t:.2f}    {rec:.3f}      {prec:.3f}        {n_pred}")


if __name__ == "__main__":
    main()
