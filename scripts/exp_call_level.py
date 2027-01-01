"""
exp_call_level.py
Experiment (B3): is prediction more reliable at the CALL level than per-segment?

Uses the segment model's HONEST out-of-fold (leave-one-call-out) predictions, then
aggregates per call (majority vote) and compares to each call's overall label
(majority of its segment labels). No new training, no leakage. Reports both the
3-class dominant-emotion task and the product-relevant binary "review-worthy
(negative) call vs not".
"""
import os, sys, csv, json, re, glob, warnings
import numpy as np
warnings.filterwarnings("ignore")
from collections import defaultdict, Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fusion_features import features_from_report_segment
from metrics_util import report, cohen_kappa

LABELS = ["Positive", "Neutral", "Negative"]


def cid(s):
    m = re.search(r"recording-1-(\d{7})", s or "")
    return m.group(1) if m else None


def main():
    # labels
    ann = defaultdict(dict)
    with open(os.path.join(ROOT, "data/ground_truth/annotations.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            c = cid(r.get("call") or ""); lab = (r.get("label") or "").strip()
            if c and lab in LABELS:
                try: ann[c][int(float(r.get("start") or -1))] = lab
                except ValueError: pass
    # latest reports
    best = {}
    for p in glob.glob(os.path.join(ROOT, "outputs/demo_report_*.json")):
        try: rep = json.load(open(p, encoding="utf-8"))
        except Exception: continue
        c = cid(rep.get("source_file", "")); g = rep.get("generated_at", "")
        if c and (c not in best or g > best[c][0]): best[c] = (g, p)

    X, y, groups = [], [], []
    for c, (g, path) in sorted(best.items()):
        gold = ann.get(c, {})
        if not gold: continue
        rep = json.load(open(path, encoding="utf-8"))
        for s in rep.get("segments", []):
            if s.get("skipped"): continue
            st = int(round(float(s["time_start"])))
            if st in gold:
                X.append(features_from_report_segment(s)); y.append(gold[st]); groups.append(c)
    X = np.array(X); y = np.array(y); groups = np.array(groups)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    mdl = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0)
    oof = cross_val_predict(mdl, X, y, groups=groups, cv=LeaveOneGroupOut())

    # ── segment-level (reference) ────────────────────────────────────────────
    print("SEGMENT-LEVEL (reference): kappa=%.4f  n=%d\n"
          % (cohen_kappa(list(y), list(oof)), len(y)))

    # ── aggregate to call level ──────────────────────────────────────────────
    def majority(vals):
        return Counter(vals).most_common(1)[0][0]

    call_true, call_pred = [], []
    bin_true, bin_pred = [], []
    NEG_FRAC = 0.30   # a call is "review-worthy" if >=30% of segments are Negative
    for c in sorted(set(groups)):
        m = groups == c
        yt, yp = list(y[m]), list(oof[m])
        call_true.append(majority(yt))
        call_pred.append(majority(yp))
        bin_true.append("Negative" if (yt.count("Negative") / len(yt)) >= NEG_FRAC else "NotNeg")
        bin_pred.append("Negative" if (yp.count("Negative") / len(yp)) >= NEG_FRAC else "NotNeg")

    report(call_true, call_pred,
           title="B3 CALL-LEVEL — dominant emotion (35 calls, aggregated OOF)",
           references=[("segment-level", cohen_kappa(list(y), list(oof))),
                       ("human ceiling(seg)", 0.4553)])

    # binary review-worthy
    n = len(bin_true)
    acc = sum(a == b for a, b in zip(bin_true, bin_pred)) / n
    print("\n" + "=" * 60)
    print("  B3 CALL-LEVEL — binary 'review-worthy (Negative) call'")
    print("=" * 60)
    print(f"  n={n} calls  accuracy={acc:.1%}  kappa={cohen_kappa(bin_true, bin_pred):.4f}")
    tp = sum(a == 'Negative' and b == 'Negative' for a, b in zip(bin_true, bin_pred))
    fp = sum(a != 'Negative' and b == 'Negative' for a, b in zip(bin_true, bin_pred))
    fn = sum(a == 'Negative' and b != 'Negative' for a, b in zip(bin_true, bin_pred))
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec  = tp / (tp + fn) if (tp + fn) else 0
    print(f"  review-worthy: precision={prec:.2f} recall={rec:.2f}  "
          f"(caught {tp}/{tp+fn} negative calls)")


if __name__ == "__main__":
    main()
