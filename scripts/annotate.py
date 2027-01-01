# annotate.py
# Annotation tool for labeling call center segments
# Shows each transcript, you press a key to label it
# Saves progress automatically so you can stop and resume anytime
#
# Controls:
#   1 = Negative   (complaint, frustration, anger)
#   2 = Positive   (satisfaction, thank you, resolved)
#   3 = Neutral    (question, information request, neutral statement)
#   s = Skip       (agent turn, too unclear to label)
#   u = Undo       (go back one segment)
#   q = Quit       (saves progress automatically)

import os
import sys
import json
import glob
import webbrowser
import tempfile
sys.path.insert(0, "scripts")

# ════════════════════════════════════════════════
# SETTINGS
# ════════════════════════════════════════════════
RESULTS_DIR     = "outputs/baseline"
ANNOTATIONS_DIR = "data/ground_truth"
os.makedirs(ANNOTATIONS_DIR, exist_ok=True)

LABEL_MAP = {
    "1": "Negative",
    "2": "Positive",
    "3": "Neutral",
    "s": "SKIP",
}

# ════════════════════════════════════════════════
# LOAD ALL SEGMENTS FROM ALL CALL JSON FILES
# ════════════════════════════════════════════════
def load_all_segments():
    """
    Loads all analyzed segments from the JSON result files.
    Only loads segments that have actual transcripts (status=analyzed).
    """
    json_files = glob.glob(os.path.join(RESULTS_DIR, "*_results.json"))

    if not json_files:
        print(f"No result files found in {RESULTS_DIR}")
        print("Run analyze_all_calls.py first")
        sys.exit(1)

    all_segments = []
    for json_file in sorted(json_files):
        call_name = os.path.basename(json_file).replace("_results.json", "")
        with open(json_file, "r", encoding="utf-8") as f:
            results = json.load(f)

        for r in results:
            if r["status"] == "analyzed" and r.get("transcript"):
                all_segments.append({
                    "call":       call_name,
                    "window":     r["window"],
                    "start":      r["start"],
                    "end":        r["end"],
                    "transcript": r["transcript"],
                    "auto_label": r.get("emotion"),
                    "auto_conf":  r.get("confidence"),
                    "segment_id": f"{call_name}_w{r['window']}"
                })

    return all_segments

# ════════════════════════════════════════════════
# LOAD EXISTING ANNOTATIONS (resume support)
# ════════════════════════════════════════════════
def load_annotations(output_path):
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

# ════════════════════════════════════════════════
# SAVE ANNOTATIONS
# ════════════════════════════════════════════════
def save_annotations(annotations, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

# ════════════════════════════════════════════════
# DISPLAY HELPERS
# ════════════════════════════════════════════════
def clear():
    os.system('cls' if os.name == 'nt' else 'clear')

def print_header(current, total, annotated, skipped):
    print("=" * 65)
    print("  CALL CENTER EMOTION ANNOTATION TOOL")
    print("=" * 65)
    print(f"  Progress: {current}/{total} segments")
    bar_filled = int((current / total) * 40)
    bar = "█" * bar_filled + "░" * (40 - bar_filled)
    print(f"  [{bar}] {current/total*100:.0f}%")
    print(f"  Labeled: {annotated}  |  Skipped: {skipped}  |  Remaining: {total - current}")
    print("=" * 65)

def show_arabic_in_browser(seg, index, total):
    """
    Opens a browser tab showing the Arabic transcript correctly RTL.
    Much better than terminal for Arabic text.
    """
    emoji = {
        "Negative": "🔴", "Positive": "🟢",
        "Neutral": "🟡", "Uncertain": "⚪"
    }.get(seg['auto_label'], "⚪")

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Segment {index}/{total}</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                background: #1e1e1e;
                color: #ffffff;
                padding: 30px;
                max-width: 700px;
                margin: auto;
            }}
            .header {{
                background: #2d2d2d;
                padding: 15px 20px;
                border-radius: 8px;
                margin-bottom: 20px;
                display: flex;
                justify-content: space-between;
            }}
            .progress {{
                color: #888;
                font-size: 14px;
            }}
            .call-info {{
                color: #888;
                font-size: 13px;
                margin-bottom: 15px;
            }}
            .transcript {{
                background: #2d2d2d;
                border-right: 4px solid #4fc3f7;
                padding: 20px 25px;
                border-radius: 8px;
                font-size: 22px;
                line-height: 1.8;
                direction: rtl;
                text-align: right;
                font-family: 'Arial', 'Tahoma', sans-serif;
                color: #ffffff;
                margin-bottom: 20px;
            }}
            .auto-pred {{
                background: #2d2d2d;
                padding: 12px 20px;
                border-radius: 8px;
                font-size: 16px;
                margin-bottom: 20px;
            }}
            .controls {{
                background: #2d2d2d;
                padding: 15px 20px;
                border-radius: 8px;
                font-size: 15px;
                line-height: 2;
            }}
            .key {{
                background: #4fc3f7;
                color: #000;
                padding: 2px 8px;
                border-radius: 4px;
                font-weight: bold;
                margin-right: 5px;
            }}
            .neg {{ color: #ff6b6b; }}
            .pos {{ color: #69db7c; }}
            .neu {{ color: #ffd43b; }}
        </style>
    </head>
    <body>
        <div class="header">
            <span>Segment <strong>{index}</strong> of <strong>{total}</strong></span>
            <span class="progress">{index/total*100:.0f}% complete</span>
        </div>

        <div class="call-info">
            📞 Call: {seg['call']}<br>
            ⏱ Time: {seg['start']}s — {seg['end']}s
        </div>

        <div class="transcript">
            {seg['transcript']}
        </div>

        <div class="auto-pred">
            🤖 Auto-prediction: {emoji} <strong>{seg['auto_label']}</strong>
            ({seg['auto_conf']}% confidence)
        </div>

        <div class="controls">
            <span class="key">1</span> <span class="neg">🔴 Negative</span>
            — complaint, frustration, anger<br>
            <span class="key">2</span> <span class="pos">🟢 Positive</span>
            — satisfied, resolved, grateful<br>
            <span class="key">3</span> <span class="neu">🟡 Neutral</span>
            — question, info request, normal<br>
            <span class="key">s</span> ⏭ Skip
            — agent turn / unclear / noise<br>
            <span class="key">u</span> ↩ Undo — go back one<br>
            <span class="key">q</span> 💾 Quit — save and exit
        </div>
    </body>
    </html>
    """

    # Write to temp file and open in browser
    with tempfile.NamedTemporaryFile(
        mode='w', suffix='.html',
        delete=False, encoding='utf-8'
    ) as f:
        f.write(html)
        temp_path = f.name

    webbrowser.open(f'file:///{temp_path}')

def print_controls():
    print()
    print("  ┌─ YOUR LABEL ──────────────────────────────────────")
    print("  │  [1] 🔴 Negative  — complaint, frustration, anger")
    print("  │  [2] 🟢 Positive  — satisfied, resolved, grateful")
    print("  │  [3] 🟡 Neutral   — question, info request, normal")
    print("  │  [s] ⏭  Skip      — agent turn / unclear / noise")
    print("  │  [u] ↩  Undo      — go back one segment")
    print("  │  [q] 💾 Quit      — save and exit")
    print("  └───────────────────────────────────────────────────")
    print()

# ════════════════════════════════════════════════
# STATISTICS
# ════════════════════════════════════════════════
def print_stats(annotations):
    if not annotations:
        return
    labels = [v["label"] for v in annotations.values() if v["label"] != "SKIP"]
    if not labels:
        return
    total = len(labels)
    neg = labels.count("Negative")
    pos = labels.count("Positive")
    neu = labels.count("Neutral")
    skipped = sum(1 for v in annotations.values() if v["label"] == "SKIP")

    print(f"\n{'='*65}")
    print(f"  ANNOTATION STATISTICS")
    print(f"{'='*65}")
    print(f"  Total labeled:  {total}")
    print(f"  Skipped:        {skipped}")
    print(f"  🔴 Negative:    {neg} ({neg/total*100:.0f}%)" if total else "")
    print(f"  🟢 Positive:    {pos} ({pos/total*100:.0f}%)" if total else "")
    print(f"  🟡 Neutral:     {neu} ({neu/total*100:.0f}%)" if total else "")

    # Agreement with auto-labels
    agree = sum(
        1 for v in annotations.values()
        if v["label"] != "SKIP" and v["label"] == v.get("auto_label")
    )
    if total > 0:
        print(f"\n  Agreement with auto-labels: {agree}/{total} ({agree/total*100:.0f}%)")
        print(f"  Corrections made: {total-agree} ({(total-agree)/total*100:.0f}%)")

# ════════════════════════════════════════════════
# EXPORT TO CSV FOR FINE-TUNING
# ════════════════════════════════════════════════
def export_csv(annotations, segments_by_id, output_path):
    """
    Exports labeled data as CSV ready for fine-tuning TuniBert.
    Format: text, label
    """
    import csv
    rows = []
    for seg_id, ann in annotations.items():
        if ann["label"] == "SKIP":
            continue
        seg = segments_by_id.get(seg_id)
        if not seg:
            continue
        rows.append({
            "text":      seg["transcript"],
            "label":     ann["label"],
            "call":      seg["call"],
            "start":     seg["start"],
            "end":       seg["end"],
            "auto_label": seg["auto_label"],
            "corrected": ann["label"] != seg["auto_label"]
        })

    csv_path = output_path.replace(".json", ".csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"  CSV exported to: {csv_path}")
    print(f"  Total rows: {len(rows)}")
    return csv_path

# ════════════════════════════════════════════════
# MAIN ANNOTATION LOOP
# ════════════════════════════════════════════════
def run_annotation():
    output_path = os.path.join(ANNOTATIONS_DIR, "annotations.json")

    # Load segments
    segments = load_all_segments()
    total    = len(segments)
    segments_by_id = {s["segment_id"]: s for s in segments}

    # Load existing annotations
    annotations = load_annotations(output_path)
    already_done = set(annotations.keys())

    print(f"\nLoaded {total} segments from {len(set(s['call'] for s in segments))} calls")
    print(f"Already annotated: {len(already_done)}")

    if len(already_done) == total:
        print("\nAll segments already annotated!")
        print_stats(annotations)
        export_csv(annotations, segments_by_id, output_path)
        return

    # Filter out already annotated
    remaining = [s for s in segments if s["segment_id"] not in already_done]
    print(f"Remaining to annotate: {len(remaining)}")
    print("\nPress ENTER to start...")
    input()

    history  = []  # for undo support
    i        = 0

    while i < len(remaining):
        seg = remaining[i]

        # Stats
        annotated = len([v for v in annotations.values() if v["label"] != "SKIP"])
        skipped   = len([v for v in annotations.values() if v["label"] == "SKIP"])
        current   = len(already_done) + i + 1

        clear()
        print_header(current, total, annotated, skipped)
        show_arabic_in_browser(seg, current, total)
        print_controls()

        # Get input
        key = input("  Your label: ").strip().lower()

        if key == "q":
            # Save and quit
            save_annotations(annotations, output_path)
            print(f"\n  Progress saved. {len(annotations)}/{total} segments annotated.")
            print_stats(annotations)
            if len(annotations) >= 50:
                export_csv(annotations, segments_by_id, output_path)
            break

        elif key == "u":
            # Undo
            if history:
                last_id = history.pop()
                if last_id in annotations:
                    del annotations[last_id]
                    save_annotations(annotations, output_path)
                i = max(0, i - 1)
                print("  ↩ Undone")
            else:
                print("  Nothing to undo")
            continue

        elif key in LABEL_MAP:
            label = LABEL_MAP[key]

            annotations[seg["segment_id"]] = {
                "label":      label,
                "auto_label": seg["auto_label"],
                "auto_conf":  seg["auto_conf"],
                "transcript": seg["transcript"],
                "call":       seg["call"],
                "start":      seg["start"],
                "end":        seg["end"],
            }

            history.append(seg["segment_id"])

            # Auto-save every 10 annotations
            if len(annotations) % 10 == 0:
                save_annotations(annotations, output_path)

            # Show confirmation
            emoji = {"Negative":"🔴","Positive":"🟢","Neutral":"🟡","SKIP":"⏭"}.get(label,"")
            print(f"\n  {emoji} Labeled as: {label}")

            i += 1

        else:
            print("  Invalid key. Use 1, 2, 3, s, u, or q")
            input("  Press ENTER to continue...")
            continue

    else:
        # Finished all segments
        save_annotations(annotations, output_path)
        clear()
        print("\n" + "="*65)
        print("  ALL SEGMENTS ANNOTATED!")
        print("="*65)
        print_stats(annotations)
        export_csv(annotations, segments_by_id, output_path)
        print(f"\n  Annotation file: {output_path}")
        print("  Ready for fine-tuning!")

if __name__ == "__main__":
    run_annotation()
