"""
compare_metrics.py
Compare old pipeline predictions (auto_label in CSV) vs new pipeline
predictions (Fix 1+2, from the two fresh demo_report JSON files) against
human ground truth, on the 2 annotated calls that have audio.

Usage: python scripts/compare_metrics.py
"""
import csv
import json
import os
import sys
from collections import Counter

# ── path helpers ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANNOTATIONS_CSV = os.path.join(ROOT, "data", "ground_truth", "annotations.csv")
OUTPUTS_DIR     = os.path.join(ROOT, "outputs")

AUDIO_CALLS = {
    "recording-1-0000056-000000000027.ulaw",
    "recording-1-0000057-00000000034.ulaw",
}
LABELS = {"Positive", "Neutral", "Negative"}

# Maps annotation call key → substring to find in demo_report source_file
CALL_SUBSTRINGS = {
    "recording-1-0000056-000000000027.ulaw": "0000056",
    "recording-1-0000057-00000000034.ulaw":  "0000057",
}

# Reports with Fix 1+2 (generated_at dates from June 2026)
FIX_REPORT_DATES = {
    "0000056": "20260607_212817",
    "0000057": "20260608_114122",
}


def load_annotations():
    rows = []
    with open(ANNOTATIONS_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            call  = (r.get("call")       or "").strip()
            label = (r.get("label")      or "").strip()
            auto  = (r.get("auto_label") or "").strip()
            start_raw = (r.get("start")  or "0").strip()
            end_raw   = (r.get("end")    or "0").strip()

            if call not in AUDIO_CALLS:
                continue
            if label not in LABELS:
                continue

            rows.append({
                "call":       call,
                "start":      float(start_raw),
                "end":        float(end_raw),
                "label":      label,
                "auto_label": auto if auto in LABELS else None,
            })
    return rows


def load_fix_report(call_key):
    date_suffix = FIX_REPORT_DATES[CALL_SUBSTRINGS[call_key]]
    path = os.path.join(OUTPUTS_DIR, f"demo_report_{date_suffix}.json")
    if not os.path.exists(path):
        print(f"  [WARN] Report not found: {path}", file=sys.stderr)
        return {}

    with open(path, encoding="utf-8") as f:
        report = json.load(f)

    print(f"  Loaded {os.path.basename(path)}: {len(report['segments'])} segments"
          f"  (generated {report.get('generated_at','?')[:16]})")

    # Build dict: time_start (float) → final_emotion
    preds = {}
    for seg in report.get("segments", []):
        if seg.get("skipped"):
            continue
        t = float(seg["time_start"])
        preds[t] = seg.get("final_emotion", "Neutral")
    return preds


def match_predictions(annotations, new_preds_by_call):
    """Match each annotation row to a new prediction.  Exact start-time match,
    with ±2 s tolerance fallback.  Returns list of (label, old_pred, new_pred)."""
    matched, unmatched = [], 0
    for row in annotations:
        call  = row["call"]
        start = row["start"]
        preds = new_preds_by_call.get(call, {})

        # Exact match
        new_pred = preds.get(start)
        if new_pred is None:
            # Tolerance fallback
            for t, v in preds.items():
                if abs(t - start) <= 2.0:
                    new_pred = v
                    break

        if new_pred is not None:
            matched.append({
                "label":    row["label"],
                "old_pred": row["auto_label"],
                "new_pred": new_pred,
            })
        else:
            unmatched += 1

    return matched, unmatched


def cohen_kappa(y_true, y_pred, labels=None):
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    n = len(y_true)
    if n == 0:
        return float("nan")
    # Observed agreement
    po = sum(1 for a, b in zip(y_true, y_pred) if a == b) / n
    # Expected agreement
    pe = sum(
        (y_true.count(c) / n) * (y_pred.count(c) / n)
        for c in labels
    )
    return (po - pe) / (1.0 - pe) if (1.0 - pe) != 0 else float("nan")


def accuracy(y_true, y_pred):
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true) if y_true else 0.0


def f1_macro(y_true, y_pred):
    labels = sorted(set(y_true))
    scores = []
    for c in labels:
        tp = sum(a == c and b == c for a, b in zip(y_true, y_pred))
        fp = sum(a != c and b == c for a, b in zip(y_true, y_pred))
        fn = sum(a == c and b != c for a, b in zip(y_true, y_pred))
        p  = tp / (tp + fp) if (tp + fp) else 0.0
        r  = tp / (tp + fn) if (tp + fn) else 0.0
        f  = 2 * p * r / (p + r) if (p + r) else 0.0
        scores.append(f)
    return sum(scores) / len(scores) if scores else 0.0


def print_metrics(label, y_true, y_pred):
    acc   = accuracy(y_true, y_pred)
    kappa = cohen_kappa(y_true, y_pred)
    f1    = f1_macro(y_true, y_pred)
    print(f"  {label:<12}  acc={acc:.1%}  kappa={kappa:.4f}  macro-F1={f1:.4f}  n={len(y_true)}")
    return kappa


def main():
    print("=" * 60)
    print("  Before / After Fix 1+2 — Kappa Comparison")
    print("=" * 60)

    # ── 1. Load annotations ───────────────────────────────────────────────────
    annotations = load_annotations()
    print(f"\nAnnotated segments from audio calls: {len(annotations)}")
    for call in AUDIO_CALLS:
        n = sum(1 for r in annotations if r["call"] == call)
        n_with_auto = sum(1 for r in annotations if r["call"] == call and r["auto_label"])
        print(f"  {call[-40:]}: {n} rows, {n_with_auto} with auto_label")

    # ── 2. Load new-pipeline reports ──────────────────────────────────────────
    print("\nLoading Fix 1+2 reports:")
    new_preds_by_call = {}
    for call_key in AUDIO_CALLS:
        new_preds_by_call[call_key] = load_fix_report(call_key)

    # ── 3. Match ──────────────────────────────────────────────────────────────
    matched, unmatched = match_predictions(annotations, new_preds_by_call)
    print(f"\nMatched: {len(matched)}  |  Unmatched: {unmatched}")

    # ── 4. Filter rows that have both old and new predictions ─────────────────
    rows_both = [r for r in matched if r["old_pred"] in LABELS]
    print(f"Rows with valid old auto_label AND new prediction: {len(rows_both)}")

    if not rows_both:
        print("\n[ERROR] No overlap found — cannot compare. Check time alignment.")
        return

    y_true = [r["label"]    for r in rows_both]
    y_old  = [r["old_pred"] for r in rows_both]
    y_new  = [r["new_pred"] for r in rows_both]

    # ── 5. Metrics ────────────────────────────────────────────────────────────
    print()
    print("─" * 60)
    print("  METRIC COMPARISON  (on matched segments only)")
    print("─" * 60)
    k_old = print_metrics("BEFORE (old)", y_true, y_old)
    k_new = print_metrics("AFTER  (new)", y_true, y_new)

    delta = k_new - k_old
    sign  = "+" if delta >= 0 else ""
    print(f"\n  Kappa delta: {sign}{delta:.4f}  ({'IMPROVED' if delta >= 0 else 'DECLINED'})")
    print("─" * 60)

    # ── 6. Label distribution ─────────────────────────────────────────────────
    print("\nLabel distribution (ground truth):")
    for c, n in sorted(Counter(y_true).items()):
        print(f"  {c:<10} {n:3d} ({n/len(y_true):.0%})")

    # ── 7. Error analysis ─────────────────────────────────────────────────────
    print("\nError types BEFORE:")
    old_errors = Counter(
        f"{t} → {p}" for t, p in zip(y_true, y_old) if t != p
    )
    for k, v in sorted(old_errors.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    print("\nError types AFTER:")
    new_errors = Counter(
        f"{t} → {p}" for t, p in zip(y_true, y_new) if t != p
    )
    for k, v in sorted(new_errors.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")

    # ── 8. Breakdown by call ──────────────────────────────────────────────────
    print("\nPer-call breakdown:")
    for call in AUDIO_CALLS:
        rows_c = [r for r in rows_both if True]  # all matched, per call filter:
        rows_c = [r for r, ann in zip(rows_both, [a for a in annotations if a["auto_label"] in LABELS])
                  if ann["call"] == call]
        if not rows_c:
            continue
        yt = [r["label"]    for r in rows_c]
        yo = [r["old_pred"] for r in rows_c]
        yn = [r["new_pred"] for r in rows_c]
        short = call.split("-")[2] + "-" + call.split("-")[3][:7]
        print(f"  Call {short}:")
        print_metrics("    BEFORE", yt, yo)
        print_metrics("    AFTER ", yt, yn)


if __name__ == "__main__":
    main()
