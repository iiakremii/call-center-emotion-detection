"""
train_fusion.py
Train the learned fusion model on ALL labeled data and save it for demo.py.

Retrain-ready: auto-discovers the LATEST demo_report per call in outputs/, aligns
each segment to the human label in annotations.csv (by call id + start time), builds
features via the shared fusion_features module, trains a RandomForest, prints honest
cross-validation (segment-level AND leave-one-call-out), and saves a versioned model.

When new calls arrive: label them, run demo.py --client-channel 0 on each, then just
re-run this script. No code changes, no hardcoded paths.

Usage:
    python scripts/train_fusion.py
"""
import os, sys, csv, json, glob, re, datetime, warnings
import numpy as np
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
from fusion_features import features_from_report_segment, FEATURE_NAMES, LABELS

ANN_CSV     = os.path.join(ROOT, "data", "ground_truth", "annotations.csv")
OUTPUTS_DIR = os.path.join(ROOT, "outputs")
MODEL_PATH  = os.path.join(ROOT, "models", "fusion_rf.joblib")


def call_id(name):
    m = re.search(r"recording-1-(\d+)", name or "")
    return m.group(1) if m else None


def load_annotations():
    out = {}
    with open(ANN_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cid   = call_id((r.get("call") or "").strip())
            label = (r.get("label") or "").strip()
            if cid is None or label not in LABELS:
                continue
            try:
                start = int(float(r.get("start") or -1))
            except ValueError:
                continue
            if start >= 0:
                out.setdefault(cid, {})[start] = label
    return out


def latest_report_per_call():
    """Scan outputs/ and keep the most recent demo_report per call id."""
    best = {}   # cid -> (generated_at, path)
    for path in glob.glob(os.path.join(OUTPUTS_DIR, "demo_report_*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                rep = json.load(f)
        except Exception:
            continue
        cid = call_id(rep.get("source_file", ""))
        if cid is None:
            continue
        gen = rep.get("generated_at", "")
        if cid not in best or gen > best[cid][0]:
            best[cid] = (gen, path)
    return {cid: path for cid, (gen, path) in best.items()}


def build_dataset():
    ann = load_annotations()
    reports = latest_report_per_call()

    X, y, groups = [], [], []
    used_calls = []
    for cid, path in sorted(reports.items()):
        gold = ann.get(cid)
        if not gold:
            continue
        with open(path, encoding="utf-8") as f:
            rep = json.load(f)
        matched = 0
        for seg in rep.get("segments", []):
            if seg.get("skipped"):
                continue
            start = int(round(float(seg["time_start"])))
            if start in gold:
                X.append(features_from_report_segment(seg))
                y.append(gold[start])
                groups.append(cid)
                matched += 1
        if matched:
            used_calls.append((cid, matched, os.path.basename(path)))
    return np.array(X, dtype=float), np.array(y), np.array(groups), used_calls


def main():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_predict
    from sklearn.metrics import cohen_kappa_score, accuracy_score, confusion_matrix
    import joblib

    X, y, groups, used_calls = build_dataset()
    if len(y) == 0:
        print("No aligned training data found. Run demo.py on the annotated calls first.")
        sys.exit(1)

    from collections import Counter
    print(f"Training data: {len(y)} segments from {len(used_calls)} calls")
    for cid, n, rep in used_calls:
        print(f"   {cid}: {n:>3} segments  ({rep})")
    print(f"   label distribution: {dict(Counter(y))}\n")

    clf_factory = lambda: RandomForestClassifier(
        n_estimators=400, class_weight="balanced", random_state=0
    )

    # ── honest cross-validation ──────────────────────────────────────────────
    # Segment-level (optimistic: within-call correlation leaks)
    seg_ks = []
    for seed in range(10):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        yp = cross_val_predict(clf_factory(), X, y, cv=cv)
        seg_ks.append(cohen_kappa_score(y, yp))
    seg_kappa = float(np.mean(seg_ks))

    # Leave-one-call-out (honest: tests generalisation to unseen calls)
    loco_kappa = loco_acc = None
    if len(set(groups)) >= 2:
        yp = cross_val_predict(clf_factory(), X, y, groups=groups, cv=LeaveOneGroupOut())
        loco_kappa = float(cohen_kappa_score(y, yp))
        loco_acc   = float(accuracy_score(y, yp))

    print("Cross-validation:")
    print(f"   segment 10x5-fold   kappa = {seg_kappa:.4f}  (optimistic)")
    if loco_kappa is not None:
        try:
            from metrics_util import report as metrics_report
            metrics_report(list(y), list(yp),
                           title="LEAVE-ONE-CALL-OUT (honest, unseen calls)",
                           references=[("human ceiling", 0.4553),
                                       ("hand-rules", 0.025)])
        except Exception:
            print(f"   leave-one-call-out  kappa = {loco_kappa:.4f}  acc = {loco_acc:.1%}")
            cm = confusion_matrix(y, yp, labels=LABELS)
            print("        " + "".join(f"{'P_'+l[:3]:>8}" for l in LABELS))
            for i, l in enumerate(LABELS):
                print(f"   T_{l[:3]:<4}" + "".join(f"{cm[i][j]:>8}" for j in range(3)))

    # ── fit final model on ALL data and save ─────────────────────────────────
    model = clf_factory().fit(X, y)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    bundle = {
        "model":          model,
        "feature_names":  FEATURE_NAMES,
        "labels":         LABELS,
        "trained_at":     datetime.datetime.now().isoformat(timespec="seconds"),
        "n_samples":      int(len(y)),
        "n_calls":        int(len(set(groups))),
        "cv_kappa_segment": round(seg_kappa, 4),
        "cv_kappa_loco":    round(loco_kappa, 4) if loco_kappa is not None else None,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"\nSaved model → {MODEL_PATH}")
    print(f"   {bundle['n_samples']} segments · {bundle['n_calls']} calls · "
          f"honest kappa {bundle['cv_kappa_loco']}")
    print("\ndemo.py will now use this model automatically (rule-based fusion is the fallback).")


if __name__ == "__main__":
    main()
