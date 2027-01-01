"""
ceiling_compare.py
Apples-to-apples human-ceiling comparison.

The headline ceiling (compare_annotators.py) is human-vs-human kappa over the 4
double-labeled calls; the deployed model's 0.4678 is LOCO over all 35 calls. Those
are different segment sets, so comparing them directly is unfair. This script
restricts EVERYTHING to the exact segments that have all three of:
  - a primary label (you, annotations.csv),
  - a second label (friend, annotations_second.csv),
  - an honest model prediction (leave-one-call-out OOF, same RF as deployed),
then reports, on that identical set:
  human vs human     (the ceiling)
  model vs you       (model–human)
  model vs friend    (model–human)
plus the model's kappa over ALL annotated segments of those same calls.
"""
import os, sys, csv, json, re, glob, warnings
import numpy as np
warnings.filterwarnings("ignore")
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fusion_features import features_from_report_segment
from metrics_util import cohen_kappa

LABELS    = ["Positive", "Neutral", "Negative"]
ANN       = os.path.join(ROOT, "data/ground_truth/annotations.csv")
SECOND    = os.path.join(ROOT, "data/ground_truth/annotations_second.csv")


def cid(s):
    m = re.search(r"(\d{7})", s or "")
    return m.group(1) if m else None


def load_labels(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            c = cid((r.get("call") or "").strip())
            lab = (r.get("label") or "").strip().capitalize()
            if c is None or lab not in LABELS:
                continue
            try:
                st = int(float(r.get("start") or -1))
            except ValueError:
                continue
            if st >= 0:
                out[(c, st)] = lab
    return out


def kappa_on(keys, A, B):
    a = [A[k] for k in keys]
    b = [B[k] for k in keys]
    agree = sum(x == y for x, y in zip(a, b))
    return cohen_kappa(a, b), agree, len(keys)


def main():
    you    = load_labels(ANN)
    friend = load_labels(SECOND)

    # ── honest model predictions (LOCO OOF), keyed by (call, start) ──────────────
    best = {}
    for p in glob.glob(os.path.join(ROOT, "outputs/demo_report_*.json")):
        try:
            rep = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        c, g = cid(rep.get("source_file", "")), rep.get("generated_at", "")
        if c and (c not in best or g > best[c][0]):
            best[c] = (g, p)

    X, y, groups, keys = [], [], [], []
    for c, (g, path) in sorted(best.items()):
        rep = json.load(open(path, encoding="utf-8"))
        for s in rep.get("segments", []):
            if s.get("skipped"):
                continue
            st = int(round(float(s["time_start"])))
            if (c, st) in you:
                X.append(features_from_report_segment(s))
                y.append(you[(c, st)])
                groups.append(c)
                keys.append((c, st))
    X = np.array(X); y = np.array(y); groups = np.array(groups)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    mdl = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0)
    oof = cross_val_predict(mdl, X, y, groups=groups, cv=LeaveOneGroupOut())
    model = {keys[i]: oof[i] for i in range(len(keys))}

    # ── the 4 double-labeled calls ───────────────────────────────────────────────
    ceiling_calls = sorted({c for (c, _) in friend})
    print("=" * 62)
    print("  FAIR HEAD-TO-HEAD — same segments for everyone")
    print("=" * 62)
    print(f"  Double-labeled calls: {', '.join(ceiling_calls)}")

    # S = segments with you + friend + model prediction
    S = sorted(set(you) & set(friend) & set(model))
    print(f"\n  Segments with all 3 (you + friend + model): n={len(S)}")
    hh = kappa_on(S, you, friend)
    mu = kappa_on(S, model, you)
    mf = kappa_on(S, model, friend)
    print(f"  {'human  vs human  (CEILING)':<32} kappa={hh[0]:.4f}   agree {hh[1]}/{hh[2]}")
    print(f"  {'model  vs you':<32} kappa={mu[0]:.4f}   agree {mu[1]}/{mu[2]}")
    print(f"  {'model  vs friend':<32} kappa={mf[0]:.4f}   agree {mf[1]}/{mf[2]}")
    gap = hh[0] - mu[0]
    print(f"\n  GAP (human-human  −  model-you): {gap:+.4f}")

    # ── model's kappa over ALL annotated segments of those calls (broader) ──────
    allcalls = sorted([k for k in (set(you) & set(model)) if k[0] in ceiling_calls])
    mk = kappa_on(allcalls, model, you)
    print(f"\n  Model vs you on ALL segments of those calls: "
          f"kappa={mk[0]:.4f}  (n={mk[2]})")

    # ── reference: deployed model over all 35 calls ─────────────────────────────
    full = cohen_kappa(list(y), list(oof))
    print(f"  Model LOCO over ALL 35 calls (deployed number): kappa={full:.4f}  (n={len(y)})")


if __name__ == "__main__":
    main()
