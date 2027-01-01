import csv
import glob
import json
import os
from collections import Counter, defaultdict

LABELS_3CLASS = ["Negative", "Neutral", "Positive"]
LABELS_BINARY = ["Negative", "NotNegative"]


def norm_time(value):
    return round(float(value), 1)


def map_prosody_to_emotion(hint):
    if not hint:
        return None

    negative_hints = {"Frustrated", "Angry/Stressed", "Sad/Distressed", "Stressed"}
    neutral_hints = {"Neutral", "Calm/Neutral", "Calm"}

    if hint in negative_hints:
        return "Negative"
    if hint in neutral_hints:
        return "Neutral"
    return None


def to_binary(label):
    return "Negative" if label == "Negative" else "NotNegative"


def safe_div(num, den):
    return (num / den) if den else 0.0


def confusion_matrix(y_true, y_pred, labels):
    idx = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]

    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            matrix[idx[t]][idx[p]] += 1

    return matrix


def classification_report(y_true, y_pred, labels):
    matrix = confusion_matrix(y_true, y_pred, labels)
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[i][i] for i in range(len(labels)))

    per_class = {}
    supports = []
    precision_vals = []
    recall_vals = []
    f1_vals = []

    for i, label in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels))) - tp
        fn = sum(matrix[i][c] for c in range(len(labels))) - tp
        support = sum(matrix[i])

        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

        supports.append(support)
        precision_vals.append(precision)
        recall_vals.append(recall)
        f1_vals.append(f1)

    macro = {
        "precision": round(sum(precision_vals) / len(labels), 4),
        "recall": round(sum(recall_vals) / len(labels), 4),
        "f1": round(sum(f1_vals) / len(labels), 4),
    }

    weighted_den = sum(supports) if supports else 1
    weighted = {
        "precision": round(sum(p * s for p, s in zip(precision_vals, supports)) / weighted_den, 4),
        "recall": round(sum(r * s for r, s in zip(recall_vals, supports)) / weighted_den, 4),
        "f1": round(sum(f * s for f, s in zip(f1_vals, supports)) / weighted_den, 4),
    }

    return {
        "accuracy": round(safe_div(correct, total), 4),
        "samples": total,
        "labels": labels,
        "confusion_matrix": matrix,
        "per_class": per_class,
        "macro_avg": macro,
        "weighted_avg": weighted,
    }


def load_ground_truth(csv_path):
    gt = {}
    conflicts = []

    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = (row.get("label") or "").strip()
            call = (row.get("call") or "").strip()

            if not label or label == "SKIP" or label not in LABELS_3CLASS:
                continue
            if not call:
                continue

            key = (call, norm_time(row.get("start", 0.0)), norm_time(row.get("end", 0.0)))
            if key in gt and gt[key]["label"] != label:
                conflicts.append({"key": key, "existing": gt[key]["label"], "new": label})
                continue

            gt[key] = {
                "label": label,
                "text": row.get("text", ""),
                "auto_label": row.get("auto_label", ""),
                "corrected": row.get("corrected", ""),
            }

    return gt, conflicts


def load_fused_predictions(pattern):
    preds = {}
    files = sorted(glob.glob(pattern))

    for path in files:
        call_name = os.path.basename(path).replace("_fused.json", "")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        for row in data:
            key = (call_name, norm_time(row.get("start", 0.0)), norm_time(row.get("end", 0.0)))
            preds[key] = {
                "text_label": row.get("text_label"),
                "final_label": row.get("final_label"),
                "prosody_hint": row.get("prosody_hint"),
                "prosody_emotion": map_prosody_to_emotion(row.get("prosody_hint")),
                "fusion_rule": row.get("fusion_rule"),
                "final_conf": row.get("final_conf"),
            }

    return preds, files


def main():
    gt_path = os.path.join("data", "ground_truth", "annotations.csv")
    fused_pattern = os.path.join("outputs", "baseline", "*_fused.json")
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)

    gt, conflicts = load_ground_truth(gt_path)
    preds, pred_files = load_fused_predictions(fused_pattern)

    if not gt:
        print("No usable ground-truth labels found in data/ground_truth/annotations.csv")
        return
    if not pred_files:
        print("No fused files found in outputs/baseline/*_fused.json")
        return

    y_true = []
    y_text = []
    y_fused = []

    y_true_prosody = []
    y_prosody = []

    matched_rows = []
    unmatched_gt = []

    for key, gt_row in gt.items():
        pred = preds.get(key)
        if not pred:
            unmatched_gt.append(key)
            continue

        true_label = gt_row["label"]
        text_label = pred.get("text_label")
        final_label = pred.get("final_label")

        if text_label not in LABELS_3CLASS:
            text_label = "Neutral"
        if final_label not in LABELS_3CLASS:
            final_label = "Neutral"

        y_true.append(true_label)
        y_text.append(text_label)
        y_fused.append(final_label)

        prosody_emotion = pred.get("prosody_emotion")
        if prosody_emotion in LABELS_3CLASS:
            y_true_prosody.append(true_label)
            y_prosody.append(prosody_emotion)

        matched_rows.append(
            {
                "call": key[0],
                "start": key[1],
                "end": key[2],
                "ground_truth": true_label,
                "text_label": text_label,
                "final_label": final_label,
                "prosody_hint": pred.get("prosody_hint"),
                "prosody_emotion": prosody_emotion,
                "fusion_rule": pred.get("fusion_rule"),
                "final_conf": pred.get("final_conf"),
            }
        )

    gt_keys = set(gt.keys())
    pred_keys = set(preds.keys())
    unmatched_pred = sorted(list(pred_keys - gt_keys))

    if not y_true:
        print("No overlap between annotations and fused predictions.")
        return

    text_report_3 = classification_report(y_true, y_text, LABELS_3CLASS)
    fused_report_3 = classification_report(y_true, y_fused, LABELS_3CLASS)

    y_true_bin = [to_binary(x) for x in y_true]
    y_text_bin = [to_binary(x) for x in y_text]
    y_fused_bin = [to_binary(x) for x in y_fused]

    text_report_bin = classification_report(y_true_bin, y_text_bin, LABELS_BINARY)
    fused_report_bin = classification_report(y_true_bin, y_fused_bin, LABELS_BINARY)

    prosody_report_3 = None
    prosody_report_bin = None
    if y_true_prosody:
        prosody_report_3 = classification_report(y_true_prosody, y_prosody, LABELS_3CLASS)
        prosody_report_bin = classification_report(
            [to_binary(x) for x in y_true_prosody],
            [to_binary(x) for x in y_prosody],
            LABELS_BINARY,
        )

    fusion_improvement = {
        "accuracy_delta_3class": round(fused_report_3["accuracy"] - text_report_3["accuracy"], 4),
        "weighted_f1_delta_3class": round(
            fused_report_3["weighted_avg"]["f1"] - text_report_3["weighted_avg"]["f1"], 4
        ),
        "accuracy_delta_binary": round(fused_report_bin["accuracy"] - text_report_bin["accuracy"], 4),
        "weighted_f1_delta_binary": round(
            fused_report_bin["weighted_avg"]["f1"] - text_report_bin["weighted_avg"]["f1"], 4
        ),
    }

    fusion_rule_counts = Counter(row["fusion_rule"] for row in matched_rows if row.get("fusion_rule"))
    call_counts = Counter(row["call"] for row in matched_rows)

    output = {
        "inputs": {
            "ground_truth_file": gt_path,
            "fused_pattern": fused_pattern,
            "fused_files_count": len(pred_files),
        },
        "coverage": {
            "ground_truth_rows": len(gt),
            "matched_rows": len(matched_rows),
            "unmatched_ground_truth": len(unmatched_gt),
            "unmatched_predictions": len(unmatched_pred),
            "prosody_evaluable_rows": len(y_true_prosody),
            "duplicate_or_conflicting_gt_rows": len(conflicts),
        },
        "distribution": {
            "ground_truth_labels": dict(Counter(y_true)),
            "text_labels": dict(Counter(y_text)),
            "fused_labels": dict(Counter(y_fused)),
            "prosody_emotion_labels": dict(Counter(y_prosody)),
            "fusion_rule_counts": dict(fusion_rule_counts),
            "matched_rows_per_call": dict(call_counts),
        },
        "metrics": {
            "text_vs_ground_truth_3class": text_report_3,
            "fused_vs_ground_truth_3class": fused_report_3,
            "text_vs_ground_truth_binary": text_report_bin,
            "fused_vs_ground_truth_binary": fused_report_bin,
            "prosody_vs_ground_truth_3class": prosody_report_3,
            "prosody_vs_ground_truth_binary": prosody_report_bin,
            "fusion_minus_text": fusion_improvement,
        },
        "samples": {
            "first_10_matches": matched_rows[:10],
            "first_20_unmatched_ground_truth": [
                {"call": k[0], "start": k[1], "end": k[2]} for k in unmatched_gt[:20]
            ],
            "first_20_unmatched_predictions": [
                {"call": k[0], "start": k[1], "end": k[2]} for k in unmatched_pred[:20]
            ],
            "first_10_gt_conflicts": [
                {
                    "call": c["key"][0],
                    "start": c["key"][1],
                    "end": c["key"][2],
                    "existing": c["existing"],
                    "new": c["new"],
                }
                for c in conflicts[:10]
            ],
        },
    }

    out_json = os.path.join(reports_dir, "evaluation_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    summary_lines = [
        "Evaluation Summary",
        "==================",
        f"Ground-truth rows used: {len(gt)}",
        f"Matched rows: {len(matched_rows)}",
        f"Unmatched GT rows: {len(unmatched_gt)}",
        f"Unmatched prediction rows: {len(unmatched_pred)}",
        "",
        "3-class metrics",
        f"- Text accuracy:  {text_report_3['accuracy']:.4f}",
        f"- Fused accuracy: {fused_report_3['accuracy']:.4f}",
        f"- Text weighted F1:  {text_report_3['weighted_avg']['f1']:.4f}",
        f"- Fused weighted F1: {fused_report_3['weighted_avg']['f1']:.4f}",
        "",
        "Binary metrics (Negative vs NotNegative)",
        f"- Text accuracy:  {text_report_bin['accuracy']:.4f}",
        f"- Fused accuracy: {fused_report_bin['accuracy']:.4f}",
        f"- Text weighted F1:  {text_report_bin['weighted_avg']['f1']:.4f}",
        f"- Fused weighted F1: {fused_report_bin['weighted_avg']['f1']:.4f}",
        "",
        "Delta (Fusion - Text)",
        f"- 3-class accuracy:  {fusion_improvement['accuracy_delta_3class']:+.4f}",
        f"- 3-class weighted F1: {fusion_improvement['weighted_f1_delta_3class']:+.4f}",
        f"- Binary accuracy:   {fusion_improvement['accuracy_delta_binary']:+.4f}",
        f"- Binary weighted F1: {fusion_improvement['weighted_f1_delta_binary']:+.4f}",
    ]

    out_txt = os.path.join(reports_dir, "evaluation_summary.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"Saved metrics JSON: {out_json}")
    print(f"Saved summary text: {out_txt}")
    print()
    print("Quick results")
    print(f"- Matched: {len(matched_rows)} / GT {len(gt)}")
    print(f"- 3-class accuracy: text {text_report_3['accuracy']:.4f} -> fused {fused_report_3['accuracy']:.4f}")
    print(f"- 3-class weighted F1: text {text_report_3['weighted_avg']['f1']:.4f} -> fused {fused_report_3['weighted_avg']['f1']:.4f}")


if __name__ == "__main__":
    main()
