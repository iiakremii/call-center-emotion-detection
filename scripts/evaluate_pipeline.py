"""
evaluate_pipeline.py
Evaluate the CURRENT pipeline (faster-whisper + channel 0) against human labels.

Aligns each pipeline 10s window's final_emotion to the annotation label with the
same start time (annotations are exactly 10s-aligned), then reports accuracy,
Cohen's kappa, per-class P/R/F1, confusion matrix, and error breakdown.

Usage:
    python scripts/evaluate_pipeline.py <report_0000056.json> <report_0000057.json>
"""
import sys, os, csv, json
from collections import Counter, defaultdict

import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNOTATIONS_CSV = os.path.join(ROOT, "data", "ground_truth", "annotations.csv")
LABELS = ["Positive", "Neutral", "Negative"]


def call_id(name):
    """Extract the numeric call id (e.g. '0000058') from a call name or path."""
    m = re.search(r"recording-1-(\d+)", name or "")
    return m.group(1) if m else None


def load_annotations():
    """Return {call_id: {start_int: label}} keyed by the numeric call id."""
    out = defaultdict(dict)
    with open(ANNOTATIONS_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cid   = call_id((r.get("call") or "").strip())
            label = (r.get("label") or "").strip()
            if cid is None or label not in LABELS:
                continue
            try:
                start = int(float(r.get("start") or -1))
            except ValueError:
                continue
            if start < 0:
                continue
            out[cid][start] = label
    return out


def load_report(path):
    """Return (call_id, {start_int: final_emotion})."""
    with open(path, encoding="utf-8") as f:
        rep = json.load(f)
    cid = call_id(rep.get("source_file", ""))
    preds = {}
    for seg in rep.get("segments", []):
        if seg.get("skipped"):
            continue
        start = int(round(float(seg["time_start"])))
        preds[start] = seg.get("final_emotion", "Neutral")
    return cid, preds


# ── metrics ──────────────────────────────────────────────────────────────────
def cohen_kappa(y_true, y_pred):
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(y_true, y_pred)) / n
    labs = set(y_true) | set(y_pred)
    pe = sum((y_true.count(c) / n) * (y_pred.count(c) / n) for c in labs)
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan")


def per_class(y_true, y_pred):
    rows = {}
    for c in LABELS:
        tp = sum(a == c and b == c for a, b in zip(y_true, y_pred))
        fp = sum(a != c and b == c for a, b in zip(y_true, y_pred))
        fn = sum(a == c and b != c for a, b in zip(y_true, y_pred))
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        rows[c] = (p, r, f, sum(1 for t in y_true if t == c))
    return rows


def confusion(y_true, y_pred):
    idx = {l: i for i, l in enumerate(LABELS)}
    m = [[0] * 3 for _ in range(3)]
    for t, p in zip(y_true, y_pred):
        m[idx[t]][idx[p]] += 1
    return m


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/evaluate_pipeline.py <report1.json> [report2.json ...]")
        sys.exit(1)

    ann = load_annotations()

    y_true, y_pred = [], []
    per_call_rows = defaultdict(lambda: ([], []))
    unmatched = 0

    for report_path in sys.argv[1:]:
        call_key, preds = load_report(report_path)
        if call_key is None:
            print(f"  [WARN] could not map report to a call: {report_path}")
            continue
        gold = ann.get(call_key, {})
        for start, label in sorted(gold.items()):
            if start in preds:
                y_true.append(label)
                y_pred.append(preds[start])
                per_call_rows[call_key][0].append(label)
                per_call_rows[call_key][1].append(preds[start])
            else:
                unmatched += 1
        print(f"  Loaded {os.path.basename(report_path)} → {call_key[-25:]}: "
              f"{len(gold)} labels, {sum(1 for s in gold if s in preds)} matched")

    print(f"\nTotal matched segments: {len(y_true)}  |  unmatched: {unmatched}")

    print("\n" + "=" * 56)
    print("  CURRENT PIPELINE vs HUMAN LABELS")
    print("=" * 56)
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    kappa = cohen_kappa(y_true, y_pred)
    pc = per_class(y_true, y_pred)
    macro_f1 = sum(pc[c][2] for c in LABELS) / 3
    interp = ("Substantial" if kappa > 0.60 else "Moderate" if kappa > 0.40
              else "Fair" if kappa > 0.20 else "Slight" if kappa > 0 else "Poor")
    print(f"  Accuracy : {acc:.1%}")
    print(f"  Kappa    : {kappa:.4f}  ({interp})")
    print(f"  Macro-F1 : {macro_f1:.4f}")
    print(f"  Baseline : 0.2528  →  delta {kappa - 0.2528:+.4f}")

    print("\n  Per-class:")
    print(f"  {'class':<10} {'prec':>6} {'rec':>6} {'f1':>6} {'support':>8}")
    for c in LABELS:
        p, r, f, s = pc[c]
        print(f"  {c:<10} {p:>6.3f} {r:>6.3f} {f:>6.3f} {s:>8}")

    print("\n  Confusion matrix (rows=true, cols=pred):")
    m = confusion(y_true, y_pred)
    print(f"  {'':<10}" + "".join(f"{'P_'+l[:3]:>8}" for l in LABELS))
    for i, l in enumerate(LABELS):
        print(f"  T_{l:<8}" + "".join(f"{m[i][j]:>8}" for j in range(3)))

    print("\n  Error types (true → pred):")
    errs = Counter(f"{t} → {p}" for t, p in zip(y_true, y_pred) if t != p)
    for k, v in errs.most_common():
        print(f"    {k}: {v}")

    print("\n  Per-call kappa:")
    for call_key, (yt, yp) in per_call_rows.items():
        k = cohen_kappa(yt, yp)
        a = sum(x == y for x, y in zip(yt, yp)) / len(yt)
        print(f"    {call_key[-25:]}: n={len(yt):>3}  acc={a:.0%}  kappa={k:.4f}")


if __name__ == "__main__":
    main()
