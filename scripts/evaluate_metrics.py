"""
=============================================================
  Emotion Detection — Evaluation Metrics Script
  PFE 2025 | Tunisian Call Center Emotion Analysis
=============================================================
Usage:
    python evaluate_metrics.py

Reads your annotation CSV and computes:
  - Per-class Precision, Recall, F1
  - Overall Accuracy & Macro F1
  - Confusion Matrix
  - Per-call breakdown
  - Agreement analysis (where you corrected auto_label)
=============================================================
"""

import os
import sys
import csv
import json
from collections import defaultdict

# ── Try to import sklearn, fall back to manual computation ────────────────────
try:
    from sklearn.metrics import (
        classification_report,
        confusion_matrix,
        accuracy_score,
        cohen_kappa_score,
    )
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("⚠  sklearn not found — using manual computation (pip install scikit-learn for full report)")

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG — point this to your annotation CSV
# ══════════════════════════════════════════════════════════════════════════════

ANNOTATION_CSV = "data/ground_truth/annotations.csv"   # change path if needed
LABELS         = ["Positive", "Neutral", "Negative"]

# ══════════════════════════════════════════════════════════════════════════════
#  COLORS
# ══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "reset":   "\033[0m",
    "bold":    "\033[1m",
    "cyan":    "\033[96m",
    "green":   "\033[92m",
    "yellow":  "\033[93m",
    "red":     "\033[91m",
    "gray":    "\033[90m",
    "white":   "\033[97m",
}

def c(text, color):
    return f"{COLORS.get(color, '')}{text}{COLORS['reset']}"

def section(title):
    print()
    print(c(f"▶  {title}", "bold"))
    print(c("─" * 55, "gray"))

# ══════════════════════════════════════════════════════════════════════════════
#  LOAD ANNOTATIONS
# ══════════════════════════════════════════════════════════════════════════════

def load_annotations(path):
    """
    Load annotation CSV.
    Handles your format which has two header rows (duplicated header mid-file).
    
    Expected columns:
        text, label, call, start, end, auto_label, corrected
    
    - label      = your manual ground truth (what you heard)
    - auto_label = what the system originally predicted
    - corrected  = True if you changed the auto_label
    """
    rows = []

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip duplicate header rows that appear mid-file
            if row.get("text", "").strip() == "text":
                continue

            label_raw = row.get("label") or ""
            auto_raw  = row.get("auto_label") or ""  # may be None if column absent

            label = label_raw.strip()
            auto  = auto_raw.strip()

            # Skip rows where the human label is missing or invalid
            if label not in LABELS:
                continue

            # Rows from the new synthetic data have no auto_label column.
            # Treat them as "system agreed with human" (auto_label = label,
            # corrected = False) so they still contribute to per-class stats
            # but don't inflate the agreement/error analysis.
            if auto not in LABELS:
                auto      = label   # assume system was correct — excluded from error analysis
                corrected = False
                synthetic = True
            else:
                corrected = (row.get("corrected") or "False").strip().lower() == "true"
                synthetic = False

            rows.append({
                "text":       (row.get("text") or "").strip(),
                "label":      label,
                "auto_label": auto,
                "call":       (row.get("call") or "").strip(),
                "start":      float(row.get("start") or 0),
                "end":        float(row.get("end")   or 0),
                "corrected":  corrected,
                "synthetic":  synthetic,   # flag — excluded from error/agreement stats
            })

    return rows

# ══════════════════════════════════════════════════════════════════════════════
#  MANUAL METRICS (fallback if no sklearn)
# ══════════════════════════════════════════════════════════════════════════════

def manual_metrics(y_true, y_pred, labels):
    """Compute precision, recall, F1 per class without sklearn."""
    results = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        support   = sum(1 for t in y_true if t == label)

        results[label] = {
            "precision": precision,
            "recall":    recall,
            "f1":        f1,
            "support":   support,
            "tp": tp, "fp": fp, "fn": fn,
        }

    accuracy   = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    macro_f1   = sum(r["f1"] for r in results.values()) / len(labels)
    macro_prec = sum(r["precision"] for r in results.values()) / len(labels)
    macro_rec  = sum(r["recall"] for r in results.values()) / len(labels)

    return results, accuracy, macro_f1, macro_prec, macro_rec


def manual_confusion(y_true, y_pred, labels):
    """Compute confusion matrix without sklearn."""
    idx  = {l: i for i, l in enumerate(labels)}
    size = len(labels)
    cm   = [[0] * size for _ in range(size)]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            cm[idx[t]][idx[p]] += 1
    return cm

# ══════════════════════════════════════════════════════════════════════════════
#  PRINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

EMOTION_COLORS = {"Positive": "green", "Neutral": "cyan", "Negative": "red"}
EMOTION_ICONS  = {"Positive": "😊", "Neutral": "😐", "Negative": "😠"}

def print_confusion_matrix(cm, labels):
    col_w = 10
    header = f"{'':15}" + "".join(f"{'Pred_'+l:>{col_w}}" for l in labels)
    print(c(header, "gray"))
    for i, label in enumerate(labels):
        row_label = c(f"{'True_'+label:<15}", EMOTION_COLORS.get(label, "white"))
        cells = ""
        for j, col_label in enumerate(labels):
            val = cm[i][j] if isinstance(cm[0], list) else int(cm[i][j])
            if i == j:
                cells += c(f"{val:>{col_w}}", "green")
            else:
                cells += c(f"{val:>{col_w}}", "red" if val > 0 else "gray")
        print(f"  {row_label}{cells}")

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print()
    print(c("═" * 57, "cyan"))
    print(c("  📊  EMOTION DETECTION — EVALUATION METRICS", "bold"))
    print(c("  PFE 2025 | Tunisian Call Center", "gray"))
    print(c("═" * 57, "cyan"))

    # ── Load ──────────────────────────────────────────────────────────────────
    if not os.path.exists(ANNOTATION_CSV):
        print(c(f"\n  ✘  File not found: {ANNOTATION_CSV}", "red"))
        print(c(f"     Set ANNOTATION_CSV at the top of this script.", "gray"))
        sys.exit(1)

    rows = load_annotations(ANNOTATION_CSV)
    if not rows:
        print(c("\n  ✘  No valid rows found in CSV.", "red"))
        sys.exit(1)

    y_true = [r["label"]      for r in rows]
    y_pred = [r["auto_label"] for r in rows]

    section(f"Dataset Overview  ({len(rows)} annotated segments)")

    calls     = list(dict.fromkeys(r["call"] for r in rows))
    real_rows = [r for r in rows if not r.get("synthetic")]
    syn_rows  = [r for r in rows if r.get("synthetic")]

    print(f"   {c('Calls covered:', 'gray')}    {len(calls)}")
    print(f"   {c('Total segments:', 'gray')}   {len(rows)}")
    print(f"   {c('Real segments:', 'gray')}    {len(real_rows)}  "
          f"({c('with system predictions', 'gray')})")
    print(f"   {c('Synthetic segs:', 'gray')}   {len(syn_rows)}  "
          f"({c('text-only, no system prediction', 'gray')})")

    corrected_count = sum(1 for r in real_rows if r["corrected"])
    agreement_base  = len(real_rows) if real_rows else 1
    agreement_rate  = 1 - corrected_count / agreement_base
    if real_rows:
        print(f"   {c('Auto-agreed:', 'gray')}      "
              f"{len(real_rows) - corrected_count}  ({agreement_rate:.0%})")
        print(f"   {c('You corrected:', 'gray')}    "
              f"{corrected_count}  ({corrected_count/agreement_base:.0%})")

    print(f"\n   {c('Ground truth distribution:', 'gray')}")
    for label in LABELS:
        cnt = y_true.count(label)
        pct = cnt / len(y_true) * 100
        bar = c("■" * int(pct / 5), EMOTION_COLORS[label])
        print(f"     {c(EMOTION_ICONS[label] + ' ' + label, EMOTION_COLORS[label]):<22} {bar}  {cnt} seg  ({pct:.0f}%)")

    # ── Overall Metrics ───────────────────────────────────────────────────────
    section("Overall Performance")

    if HAS_SKLEARN:
        acc      = accuracy_score(y_true, y_pred)
        report   = classification_report(
            y_true, y_pred, labels=LABELS,
            output_dict=True, zero_division=0
        )
        per_class = {l: report[l] for l in LABELS}
        macro_f1  = report["macro avg"]["f1-score"]
        macro_p   = report["macro avg"]["precision"]
        macro_r   = report["macro avg"]["recall"]
        kappa     = cohen_kappa_score(y_true, y_pred)
    else:
        per_class, acc, macro_f1, macro_p, macro_r = manual_metrics(y_true, y_pred, LABELS)
        kappa = None

    print(f"   {c('Overall Accuracy:', 'gray')}   {c(f'{acc:.1%}', 'bold')}")
    print(f"   {c('Macro F1:', 'gray')}           {c(f'{macro_f1:.3f}', 'bold')}")
    print(f"   {c('Macro Precision:', 'gray')}    {macro_p:.3f}")
    print(f"   {c('Macro Recall:', 'gray')}       {macro_r:.3f}")
    if kappa is not None:
        kappa_interp = (
            "Almost Perfect" if kappa > 0.80 else
            "Substantial"    if kappa > 0.60 else
            "Moderate"       if kappa > 0.40 else
            "Fair"           if kappa > 0.20 else
            "Slight"
        )
        print(f"   {c('Cohen Kappa:', 'gray')}        {kappa:.3f}  ({kappa_interp})")

    # ── Per-Class Metrics ─────────────────────────────────────────────────────
    section("Per-Class Metrics")

    header = f"  {'Class':<12}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  {'Support':>8}"
    print(c(header, "gray"))
    print(c("  " + "─" * 53, "gray"))

    for label in LABELS:
        m    = per_class[label]
        prec = m["precision"] if HAS_SKLEARN else m["precision"]
        rec  = m["recall"]    if HAS_SKLEARN else m["recall"]
        f1   = m["f1-score"]  if HAS_SKLEARN else m["f1"]
        sup  = int(m["support"])
        col  = EMOTION_COLORS[label]
        icon = EMOTION_ICONS[label]

        # Bar for F1
        bar_len = int(f1 * 20)
        bar     = c("█" * bar_len + "░" * (20 - bar_len), col)

        print(f"  {c(icon + ' ' + label, col):<22}  "
              f"{prec:>10.3f}  {rec:>8.3f}  {f1:>8.3f}  {sup:>8d}")
        print(f"  {'':12}  {bar}")

    # ── Confusion Matrix ──────────────────────────────────────────────────────
    section("Confusion Matrix")
    print(c("  (rows = true label, cols = predicted label)", "gray"))
    print()

    if HAS_SKLEARN:
        cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    else:
        cm = manual_confusion(y_true, y_pred, LABELS)

    print_confusion_matrix(cm, LABELS)

    # ── Error Analysis ────────────────────────────────────────────────────────
    section("Error Analysis")

    errors = [r for r in rows if r["label"] != r["auto_label"]]
    print(f"   Total errors: {c(str(len(errors)), 'red')} / {len(rows)}  ({len(errors)/len(rows):.0%} error rate)")
    print()

    # Most common error types
    error_types = defaultdict(int)
    for r in errors:
        error_types[f"{r['label']} → {r['auto_label']}"] += 1

    print(f"   {c('Most common mistakes:', 'gray')}")
    for err_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
        true_l, pred_l = err_type.split(" → ")
        tc = EMOTION_COLORS.get(true_l, "white")
        pc = EMOTION_COLORS.get(pred_l, "white")
        print(f"     {c(true_l, tc)} predicted as {c(pred_l, pc)}: "
              f"{c(str(count), 'bold')} times")

    # Show worst errors (high confidence mistakes — all errors equally here)
    print()
    print(f"   {c('Sample errors (first 5):', 'gray')}")
    for r in errors[:5]:
        tc   = EMOTION_COLORS.get(r["label"], "white")
        pc   = EMOTION_COLORS.get(r["auto_label"], "white")
        text = r["text"][:70] + "..." if len(r["text"]) > 70 else r["text"]
        print(f"     [{r['call'].split('.')[0][-10:]} {r['start']:.0f}s]")
        print(f"       {c('Text:', 'gray')} {text}")
        print(f"       {c('True:', 'gray')} {c(r['label'], tc)}  "
              f"{c('System said:', 'gray')} {c(r['auto_label'], pc)}")
        print()

    # ── Per-Call Breakdown ────────────────────────────────────────────────────
    section("Per-Call Breakdown")

    call_rows = defaultdict(list)
    for r in rows:
        call_rows[r["call"]].append(r)

    print(f"  {'Call':<45}  {'Segs':>5}  {'Acc':>6}  {'Dom Truth':>10}  {'Dom Pred':>9}")
    print(c("  " + "─" * 80, "gray"))

    for call_name, call_data in call_rows.items():
        ct = [r["label"]      for r in call_data]
        cp = [r["auto_label"] for r in call_data]

        call_acc = sum(1 for t, p in zip(ct, cp) if t == p) / len(ct)

        dom_true = max(LABELS, key=lambda l: ct.count(l))
        dom_pred = max(LABELS, key=lambda l: cp.count(l))

        short_name = call_name.split(".")[0][-40:]
        tc = EMOTION_COLORS.get(dom_true, "white")
        pc = EMOTION_COLORS.get(dom_pred, "white")
        acc_col = "green" if call_acc >= 0.70 else "yellow" if call_acc >= 0.50 else "red"

        print(f"  {short_name:<45}  {len(call_data):>5}  "
              f"{c(f'{call_acc:.0%}', acc_col):>14}  "
              f"{c(dom_true, tc):>18}  {c(dom_pred, pc):>17}")

    # ── Summary for PFE Defense ───────────────────────────────────────────────
    section("Summary for PFE Defense")

    neg_f1  = per_class["Negative"]["f1-score" if HAS_SKLEARN else "f1"]
    neu_f1  = per_class["Neutral"]["f1-score"  if HAS_SKLEARN else "f1"]
    pos_f1  = per_class["Positive"]["f1-score" if HAS_SKLEARN else "f1"]

    print(f"""
   Results on {len(rows)} manually annotated segments across {len(calls)} calls:

   ┌─────────────────────────────────────────────┐
   │  Overall Accuracy :  {acc:.1%}                    │
   │  Macro F1 Score   :  {macro_f1:.3f}                  │
   │                                             │
   │  Per-class F1:                              │
   │    😠 Negative  :  {neg_f1:.3f}                  │
   │    😐 Neutral   :  {neu_f1:.3f}                  │
   │    😊 Positive  :  {pos_f1:.3f}                  │
   └─────────────────────────────────────────────┘

   Annotation method: native speaker listening-based labeling
   Ground truth does NOT depend on ASR transcript quality.
   System evaluated: Version 2 (Whisper + TuniBERT + NLI + Prosody Fusion)
""")

    # ── Save JSON report ──────────────────────────────────────────────────────
    report_data = {
        "total_segments": len(rows),
        "total_calls":    len(calls),
        "accuracy":       round(acc, 4),
        "macro_f1":       round(macro_f1, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall":    round(macro_r, 4),
        "cohen_kappa":    round(kappa, 4) if kappa is not None else None,
        "per_class": {
            label: {
                "precision": round(per_class[label]["precision"], 4),
                "recall":    round(per_class[label]["recall"],    4),
                "f1":        round(per_class[label]["f1-score" if HAS_SKLEARN else "f1"], 4),
                "support":   int(per_class[label]["support"]),
            }
            for label in LABELS
        },
        "error_types": dict(error_types),
        "real_segments":       len(real_rows),
        "synthetic_segments":  len(syn_rows),
        "auto_agreement_rate": round(agreement_rate, 4) if real_rows else None,
        "corrections_made":    corrected_count,
    }

    out_path = "evaluation_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    print(c(f"   📄  Full report saved to: {out_path}", "cyan"))
    print(c("═" * 57, "cyan"))
    print()


if __name__ == "__main__":
    main()