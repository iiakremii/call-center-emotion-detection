# analyze_all_calls.py
# Runs the full pipeline on all cleaned caller files
# and saves results for each call separately
# Then produces a combined summary across all calls

import os
import sys
import json

sys.path.insert(0, "scripts")

# Import the analyze function from our existing script
from segment_and_analyze import analyze_call, load_models

def analyze_all():
    processed_dir = "data/processed_calls"
    output_dir    = "outputs/baseline"
    os.makedirs(output_dir, exist_ok=True)

    # Find all cleaned caller files
    caller_files = sorted([
        os.path.join(processed_dir, f)
        for f in os.listdir(processed_dir)
        if f.endswith("_caller_clean.wav")
    ])

    if not caller_files:
        print("No cleaned caller files found in data/processed_calls/")
        print("Run preprocess_audio.py first")
        return

    print(f"Found {len(caller_files)} cleaned caller files")
    print("="*65)

    # Load models once and reuse for all calls
    asr_model, classifier = load_models()

    all_results  = {}
    all_analyzed = []

    for call_path in caller_files:
        call_name = os.path.basename(call_path).replace("_caller_clean.wav", "")
        print(f"\n{'='*65}")
        print(f"CALL: {call_name}")
        print(f"{'='*65}")

        # Run analysis
        results = analyze_call(call_path, asr_model=asr_model, classifier=classifier)

        # Save individual call result
        out_path = os.path.join(output_dir, f"{call_name}_results.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        all_results[call_name] = results
        analyzed = [r for r in results if r["status"] == "analyzed"]
        all_analyzed.extend(analyzed)

    # ── COMBINED SUMMARY ACROSS ALL CALLS ──
    print(f"\n{'='*65}")
    print("COMBINED SUMMARY — ALL CALLS")
    print(f"{'='*65}")
    print(f"Total calls analyzed: {len(caller_files)}")
    print(f"Total segments analyzed: {len(all_analyzed)}")

    if all_analyzed:
        emotions = [r["emotion"] for r in all_analyzed]
        total    = len(emotions)
        neg = emotions.count("Negative")
        pos = emotions.count("Positive")
        neu = emotions.count("Neutral")
        unc = emotions.count("Uncertain")

        print(f"\nOverall emotion breakdown:")
        print(f"  🔴 Negative:  {neg} ({neg/total*100:.0f}%)")
        print(f"  🟢 Positive:  {pos} ({pos/total*100:.0f}%)")
        print(f"  🟡 Neutral:   {neu} ({neu/total*100:.0f}%)")
        print(f"  ⚪ Uncertain: {unc} ({unc/total*100:.0f}%)")

        print(f"\nPer-call breakdown:")
        for call_name, results in all_results.items():
            analyzed = [r for r in results if r["status"] == "analyzed"]
            if not analyzed:
                continue
            ems  = [r["emotion"] for r in analyzed]
            n    = len(ems)
            dominant = max(["Negative","Positive","Neutral"], key=lambda x: ems.count(x))
            emoji = {"Negative":"🔴","Positive":"🟢","Neutral":"🟡"}.get(dominant,"⚪")
            print(f"  {emoji} {call_name}: {dominant} "
                  f"(neg:{ems.count('Negative')} "
                  f"pos:{ems.count('Positive')} "
                  f"neu:{ems.count('Neutral')}) "
                  f"— {n} segments")

    # Save combined results
    combined_path = os.path.join(output_dir, "all_calls_summary.json")
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_calls": len(caller_files),
            "total_analyzed_segments": len(all_analyzed),
            "per_call": {
                name: {
                    "analyzed": len([r for r in res if r["status"] == "analyzed"]),
                    "skipped":  len([r for r in res if r["status"] != "analyzed"]),
                    "emotions": {
                        "negative": len([r for r in res if r.get("emotion") == "Negative"]),
                        "positive": len([r for r in res if r.get("emotion") == "Positive"]),
                        "neutral":  len([r for r in res if r.get("emotion") == "Neutral"]),
                        "uncertain":len([r for r in res if r.get("emotion") == "Uncertain"]),
                    }
                }
                for name, res in all_results.items()
            }
        }, f, ensure_ascii=False, indent=2)

    print(f"\nAll results saved to {output_dir}/")

if __name__ == "__main__":
    analyze_all()