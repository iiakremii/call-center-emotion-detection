# fusion.py
# Combines text emotion (TuniBert) + prosody features
# into a final enriched emotion label with intensity
#
# Text tells us WHAT emotion (positive/negative/neutral)
# Prosody tells us HOW INTENSE it is and catches what text misses
#
# Fusion rules:
#   Text + Prosody AGREE     → high confidence, keep label
#   Text + Prosody DISAGREE  → use prosody to adjust intensity
#   Text uncertain           → rely more on prosody
#   Audio quality poor       → flag as uncertain

import os
import sys
import json
import csv
import numpy as np
import glob

sys.path.insert(0, "scripts")

# ════════════════════════════════════════════════
# INTENSITY MAPPING
# ════════════════════════════════════════════════
def stress_to_intensity(stress_score):
    """
    Converts tonal stress score to intensity label.
    0.0-0.35  → low
    0.35-0.55 → medium
    0.55-0.70 → high
    0.70+     → very_high
    """
    if stress_score < 0.35:
        return "low"
    elif stress_score < 0.55:
        return "medium"
    elif stress_score < 0.70:
        return "high"
    else:
        return "very_high"

# ════════════════════════════════════════════════
# FUSION RULES
# ════════════════════════════════════════════════
def fuse(text_label, text_confidence,
         prosody_hint, stress_score,
         prosody_confidence):
    """
    Combines text and prosody into final emotion label.

    Returns:
        final_label     : final emotion
        intensity       : low/medium/high/very_high
        final_confidence: 0-100
        fusion_rule     : which rule fired
    """

    intensity    = stress_to_intensity(stress_score)
    text_conf_n  = text_confidence / 100.0
    pros_conf_n  = prosody_confidence

    # ── RULE 1: Both agree on negative/frustrated ──
    if text_label == "Negative" and prosody_hint in [
        "Frustrated", "Angry/Stressed", "Stressed"
    ]:
        final_conf = round((text_conf_n * 0.6 + pros_conf_n * 0.4) * 100, 1)
        return text_label, intensity, final_conf, "rule1_both_negative"

    # ── RULE 2: Text neutral but prosody says stressed ──
    if text_label == "Neutral" and prosody_hint in [
        "Frustrated", "Angry/Stressed"
    ] and stress_score > 0.55:
        final_conf = round(pros_conf_n * 0.75 * 100, 1)
        return "Negative", intensity, final_conf, "rule2_prosody_overrides_neutral"

    # ── RULE 3: Text negative but prosody says calm ──
    if text_label == "Negative" and prosody_hint in [
        "Calm/Neutral", "Neutral"
    ] and stress_score < 0.35:
        final_conf = round((text_conf_n * 0.4 + pros_conf_n * 0.4) * 100, 1)
        return "Negative", "low", final_conf, "rule3_negative_but_calm_voice"

    # ── RULE 4: Both agree on positive ──
    if text_label == "Positive" and prosody_hint in [
        "Calm/Neutral", "Neutral"
    ]:
        final_conf = round((text_conf_n * 0.6 + pros_conf_n * 0.4) * 100, 1)
        return "Positive", "low", final_conf, "rule4_both_positive"

    # ── RULE 5: Text positive but prosody stressed ──
    # Could be sarcasm or mixed emotion
    if text_label == "Positive" and prosody_hint in [
        "Frustrated", "Angry/Stressed"
    ] and stress_score > 0.60:
        final_conf = round(pros_conf_n * 0.65 * 100, 1)
        return "Negative", intensity, final_conf, "rule5_sarcasm_or_mixed"

    # ── RULE 6: Text uncertain, prosody has signal ──
    if text_label == "Uncertain" and stress_score > 0.50:
        final_conf = round(pros_conf_n * 0.70 * 100, 1)
        return "Negative", intensity, final_conf, "rule6_uncertain_text_prosody_signal"

    if text_label == "Uncertain" and stress_score < 0.35:
        final_conf = round(pros_conf_n * 0.65 * 100, 1)
        return "Neutral", "low", final_conf, "rule6_uncertain_text_calm_prosody"

    # ── RULE 7: Text neutral, prosody also neutral ──
    if text_label == "Neutral" and prosody_hint in [
        "Neutral", "Calm/Neutral"
    ]:
        final_conf = round((text_conf_n * 0.5 + pros_conf_n * 0.5) * 100, 1)
        return "Neutral", "low", final_conf, "rule7_both_neutral"

    # ── DEFAULT: Trust text, add intensity from prosody ──
    final_conf = round(text_conf_n * 0.70 * 100, 1)
    return text_label, intensity, final_conf, "default_trust_text"


# ════════════════════════════════════════════════
# LOAD AND MERGE TEXT + PROSODY RESULTS
# ════════════════════════════════════════════════
def load_text_results(call_name):
    path = f"outputs/baseline/{call_name}_results.json"
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        results = json.load(f)
    # Index by window number
    return {r["window"]: r for r in results if r["status"] == "analyzed"}

def load_prosody_results(call_name):
    # Find matching prosody CSV
    pattern = f"evaluation/{call_name}*_prosody.csv"
    files = glob.glob(pattern)
    if not files:
        return {}
    with open(files[0], encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    # Index by window number extracted from segment_id
    result = {}
    for row in rows:
        seg_id = row.get("segment_id", "")
        try:
            win_num = int(seg_id.split("_w")[-1])
            result[win_num] = row
        except:
            pass
    return result


# ════════════════════════════════════════════════
# RUN FUSION ON ONE CALL
# ════════════════════════════════════════════════
def run_fusion(call_name):
    print(f"\n{'='*70}")
    print(f"FUSION: {call_name}")
    print(f"{'='*70}")

    text_results   = load_text_results(call_name)
    prosody_results = load_prosody_results(call_name)

    if not text_results:
        print(f"No text results found for {call_name}")
        return []

    if not prosody_results:
        print(f"No prosody results found for {call_name}")
        return []

    # Get all window numbers that have both
    common_windows = set(text_results.keys()) & set(prosody_results.keys())
    print(f"Windows with both text + prosody: {len(common_windows)}")
    print()

    emoji_map = {
        "Negative": "🔴", "Positive": "🟢",
        "Neutral": "🟡", "Uncertain": "⚪"
    }

    intensity_map = {
        "low": "▁", "medium": "▃",
        "high": "▆", "very_high": "█"
    }

    print(f"{'WIN':<5} {'TIME':<12} {'TEXT':<12} {'PROSODY':<18} "
          f"{'FINAL':<12} {'INTENS':<10} {'CONF':<8} RULE")
    print("-" * 95)

    fused_results = []

    for win in sorted(common_windows):
        text = text_results[win]
        pros = prosody_results[win]

        text_label      = text.get("emotion", "Uncertain")
        text_confidence = float(text.get("confidence", 50))
        prosody_hint    = pros.get("prosody_hint", "Neutral")
        stress_score    = float(pros.get("tonal_stress_score", 0.3))
        prosody_conf    = float(pros.get("prosody_confidence", 0.5))

        # Run fusion
        final_label, intensity, final_conf, rule = fuse(
            text_label, text_confidence,
            prosody_hint, stress_score,
            prosody_conf
        )

        text_emoji  = emoji_map.get(text_label, "⚪")
        final_emoji = emoji_map.get(final_label, "⚪")
        intens_bar  = intensity_map.get(intensity, "▁")

        time_label = f"{text['start']}s-{text['end']}s"

        # Highlight changes
        changed = "✏️" if final_label != text_label else "  "

        print(f"{win:<5} {time_label:<12} "
              f"{text_emoji}{text_label:<11} "
              f"{prosody_hint:<18} "
              f"{changed}{final_emoji}{final_label:<10} "
              f"{intens_bar} {intensity:<9} "
              f"{final_conf:<8} "
              f"{rule}")

        fused_results.append({
            "window":        win,
            "start":         text["start"],
            "end":           text["end"],
            "transcript":    text.get("transcript", ""),
            "text_label":    text_label,
            "text_conf":     text_confidence,
            "prosody_hint":  prosody_hint,
            "stress_score":  stress_score,
            "final_label":   final_label,
            "intensity":     intensity,
            "final_conf":    final_conf,
            "fusion_rule":   rule,
            "was_changed":   final_label != text_label,
        })

    # ── SUMMARY ──
    if fused_results:
        labels     = [r["final_label"] for r in fused_results]
        intensities = [r["intensity"] for r in fused_results]
        changed    = [r for r in fused_results if r["was_changed"]]
        total      = len(fused_results)

        neg = labels.count("Negative")
        pos = labels.count("Positive")
        neu = labels.count("Neutral")

        print(f"\n{'='*70}")
        print(f"FUSION SUMMARY")
        print(f"{'='*70}")
        print(f"Total fused segments: {total}")
        print(f"Changed by fusion:    {len(changed)} ({len(changed)/total*100:.0f}%)")
        print()
        print(f"Final emotion breakdown:")
        print(f"  🔴 Negative: {neg} ({neg/total*100:.0f}%)")
        print(f"  🟢 Positive: {pos} ({pos/total*100:.0f}%)")
        print(f"  🟡 Neutral:  {neu} ({neu/total*100:.0f}%)")
        print()
        print(f"Intensity breakdown:")
        for level in ["very_high", "high", "medium", "low"]:
            count = intensities.count(level)
            bar   = intensity_map[level]
            print(f"  {bar} {level:<10}: {count} ({count/total*100:.0f}%)")

        # Overall verdict
        mean_stress = np.mean([r["stress_score"] for r in fused_results])
        print(f"\nMean stress score: {mean_stress:.3f}")

        if neg / total >= 0.5 and mean_stress > 0.5:
            verdict = "⚠️  HIGH PRIORITY — Negative + High Stress"
        elif neg / total >= 0.5:
            verdict = "⚠️  NEEDS ATTENTION — Majority Negative"
        elif pos / total >= 0.5:
            verdict = "✅  RESOLVED — Majority Positive"
        else:
            verdict = "ℹ️  MIXED — Monitor"

        print(f"Overall verdict: {verdict}")

    # Save fusion results
    os.makedirs("outputs/baseline", exist_ok=True)
    out_path = f"outputs/baseline/{call_name}_fused.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fused_results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to: {out_path}")

    return fused_results


# ════════════════════════════════════════════════
# RUN ON ALL CALLS
# ════════════════════════════════════════════════
def run_fusion_all():
    result_files = glob.glob("outputs/baseline/*_results.json")
    if not result_files:
        print("No result files found. Run analyze_all_calls.py first.")
        return

    call_names = [
        os.path.basename(f).replace("_results.json", "")
        for f in result_files
    ]

    print(f"Running fusion on {len(call_names)} calls...")

    all_fused = []
    for call_name in sorted(call_names):
        results = run_fusion(call_name)
        all_fused.extend(results)

    if all_fused:
        total  = len(all_fused)
        labels = [r["final_label"] for r in all_fused]
        neg    = labels.count("Negative")
        pos    = labels.count("Positive")
        neu    = labels.count("Neutral")

        print(f"\n{'='*70}")
        print(f"COMBINED FUSION SUMMARY — ALL CALLS")
        print(f"{'='*70}")
        print(f"Total segments: {total}")
        print(f"  🔴 Negative: {neg} ({neg/total*100:.0f}%)")
        print(f"  🟢 Positive: {pos} ({pos/total*100:.0f}%)")
        print(f"  🟡 Neutral:  {neu} ({neu/total*100:.0f}%)")

        changed = [r for r in all_fused if r["was_changed"]]
        print(f"\nFusion improved/changed: {len(changed)}/{total} segments ({len(changed)/total*100:.0f}%)")


# ════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════
if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_fusion(sys.argv[1])
    else:
        run_fusion_all()
