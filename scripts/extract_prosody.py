# extract_prosody.py
# Extracts prosodic features from audio segments
# These features capture what TEXT cannot:
#   - How loud someone is speaking
#   - How fast they are speaking  
#   - How their pitch varies
#   - Whether they sound tense or calm
#
# This runs AFTER segmentation, on each 10-second chunk

import os
import sys
import json
import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call
import soundfile as sf
import warnings
warnings.filterwarnings('ignore')

# ════════════════════════════════════════════════
# FEATURE EXTRACTION FUNCTIONS
# ════════════════════════════════════════════════

def extract_pitch_features(audio, sr):
    """
    Pitch = fundamental frequency of voice (F0)
    
    What it tells us:
    - High mean pitch + high variation = angry/stressed
    - Low mean pitch + low variation = sad/calm
    - Normal pitch + moderate variation = neutral
    
    We use parselmouth (Python wrapper for Praat)
    Praat is the industry standard tool for speech analysis
    """
    try:
        # Create parselmouth Sound object
        sound = parselmouth.Sound(audio, sampling_frequency=sr)

        # Extract pitch using autocorrelation method
        # pitch_floor=75Hz (below human voice)
        # pitch_ceiling=500Hz (above human voice)
        pitch = call(sound, "To Pitch", 0.0, 75, 500)

        # Get all pitch values (voiced frames only)
        pitch_values = pitch.selected_array['frequency']
        voiced = pitch_values[pitch_values > 0]  # remove unvoiced (0Hz) frames

        if len(voiced) < 5:
            # Not enough voiced frames — probably silence or noise
            return {
                "pitch_mean":    0.0,
                "pitch_std":     0.0,
                "pitch_min":     0.0,
                "pitch_max":     0.0,
                "pitch_range":   0.0,
                "voiced_ratio":  0.0,
            }

        return {
            "pitch_mean":   round(float(np.mean(voiced)), 2),
            "pitch_std":    round(float(np.std(voiced)), 2),
            "pitch_min":    round(float(np.min(voiced)), 2),
            "pitch_max":    round(float(np.max(voiced)), 2),
            "pitch_range":  round(float(np.max(voiced) - np.min(voiced)), 2),
            "voiced_ratio": round(float(len(voiced) / len(pitch_values)), 3),
        }
    except Exception as e:
        return {
            "pitch_mean": 0.0, "pitch_std": 0.0,
            "pitch_min":  0.0, "pitch_max":  0.0,
            "pitch_range": 0.0, "voiced_ratio": 0.0,
        }


def extract_energy_features(audio, sr):
    """
    Energy = loudness of speech over time
    
    What it tells us:
    - High mean energy = loud speech = anger/stress
    - High energy variance = emotional/dynamic speech
    - Low energy = quiet, calm, sad
    
    RMS = Root Mean Square = standard way to measure audio loudness
    """
    # Compute RMS energy in short frames
    frame_length = int(0.025 * sr)  # 25ms frames
    hop_length   = int(0.010 * sr)  # 10ms hop

    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    # Convert to dB for more intuitive values
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)

    return {
        "energy_mean":     round(float(np.mean(rms)), 5),
        "energy_std":      round(float(np.std(rms)), 5),
        "energy_max":      round(float(np.max(rms)), 5),
        "energy_db_mean":  round(float(np.mean(rms_db)), 2),
        "energy_db_std":   round(float(np.std(rms_db)), 2),
    }


def extract_speaking_rate(audio, sr):
    """
    Speaking rate = how fast someone is talking
    
    What it tells us:
    - Fast rate = urgency, stress, anger
    - Slow rate = sadness, hesitation, calm explanation
    - Very slow with pauses = distress, uncertainty
    
    We estimate speaking rate by counting voiced segments per second.
    """
    # Detect voiced/unvoiced regions
    frame_length = int(0.025 * sr)
    hop_length   = int(0.010 * sr)

    # Zero crossing rate — higher in unvoiced speech
    zcr = librosa.feature.zero_crossing_rate(
        audio,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    # RMS energy per frame
    rms = librosa.feature.rms(
        y=audio,
        frame_length=frame_length,
        hop_length=hop_length
    )[0]

    # A frame is "voiced" if energy is above threshold
    energy_threshold = np.mean(rms) * 0.3
    voiced_frames    = rms > energy_threshold
    voiced_ratio     = np.mean(voiced_frames)

    # Count transitions voiced→unvoiced as syllable estimate
    transitions = np.diff(voiced_frames.astype(int))
    syllable_estimate = np.sum(transitions > 0)

    duration = len(audio) / sr
    speaking_rate = syllable_estimate / duration if duration > 0 else 0

    # Count pauses (silent regions > 0.2 seconds)
    min_pause_frames = int(0.2 / (hop_length / sr))
    pause_count = 0
    pause_duration_total = 0
    in_pause = False
    pause_len = 0

    for is_voiced in voiced_frames:
        if not is_voiced:
            in_pause = True
            pause_len += 1
        else:
            if in_pause and pause_len >= min_pause_frames:
                pause_count += 1
                pause_duration_total += pause_len * (hop_length / sr)
            in_pause = False
            pause_len = 0

    return {
        "speaking_rate":        round(float(speaking_rate), 3),
        "voiced_ratio":         round(float(voiced_ratio), 3),
        "pause_count":          int(pause_count),
        "pause_duration_total": round(float(pause_duration_total), 3),
        "pause_mean_duration":  round(
            float(pause_duration_total / pause_count)
            if pause_count > 0 else 0.0, 3
        ),
    }


def extract_mfcc_features(audio, sr, n_mfcc=13):
    """
    MFCC = Mel Frequency Cepstral Coefficients
    
    What it tells us:
    - A compact fingerprint of voice quality
    - Different emotions have different MFCC patterns
    - Very standard feature in speech emotion research
    
    We extract 13 coefficients (standard in speech processing)
    and compute mean + std of each across the segment.
    """
    mfccs = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=n_mfcc,
        n_fft=int(0.025 * sr),
        hop_length=int(0.010 * sr)
    )

    features = {}
    for i in range(n_mfcc):
        features[f"mfcc_{i+1}_mean"] = round(float(np.mean(mfccs[i])), 4)
        features[f"mfcc_{i+1}_std"]  = round(float(np.std(mfccs[i])), 4)

    return features


def extract_jitter_shimmer(audio, sr):
    """
    Jitter = cycle-to-cycle variation in pitch period
    Shimmer = cycle-to-cycle variation in amplitude
    
    What they tell us:
    - High jitter/shimmer = vocal tension, stress, anger
    - Low jitter/shimmer = smooth, calm voice
    
    These are clinical voice quality measures used in
    speech pathology and emotion research.
    """
    try:
        sound = parselmouth.Sound(audio, sampling_frequency=sr)

        # PointProcess for jitter/shimmer calculation
        point_process = call(sound, "To PointProcess (periodic, cc)", 75, 500)

        jitter = call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        shimmer = call(
            [sound, point_process],
            "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6
        )

        return {
            "jitter":  round(float(jitter)  if jitter  else 0.0, 6),
            "shimmer": round(float(shimmer) if shimmer else 0.0, 6),
        }
    except:
        return {"jitter": 0.0, "shimmer": 0.0}


# ════════════════════════════════════════════════
# TONAL STRESS SCORE
# ════════════════════════════════════════════════
def compute_tonal_stress_score(features):
    """
    Combines prosodic features into a single stress/arousal score.
    
    Score ranges from 0.0 (very calm) to 1.0 (very stressed/angry)
    
    Formula based on weighted combination of normalized features:
    - High pitch variation → stress
    - High energy → loudness → arousal
    - Fast speaking rate → urgency
    - High jitter → vocal tension
    - Few pauses → rushing → stress
    """

    # Normalize each feature to 0-1 range based on expected values
    # These ranges are based on typical human speech research values

    # Pitch std: 0-100Hz range (higher = more emotional)
    pitch_std_norm = min(features.get("pitch_std", 0) / 100.0, 1.0)

    # Energy mean: typical range 0-0.1
    energy_norm = min(features.get("energy_mean", 0) / 0.05, 1.0)

    # Speaking rate: typical range 0-8 syllables/sec
    rate_norm = min(features.get("speaking_rate", 0) / 8.0, 1.0)

    # Jitter: 0-0.05 range (higher = more tense)
    jitter_norm = min(features.get("jitter", 0) / 0.05, 1.0)

    # Pause ratio: invert — fewer pauses = more rushed = more stress
    pause_ratio = features.get("pause_count", 0) / 10.0
    pause_norm  = max(0.0, 1.0 - min(pause_ratio, 1.0))

    # Weighted combination
    score = (
        pitch_std_norm * 0.30 +   # pitch variation is most important
        energy_norm    * 0.25 +   # loudness
        rate_norm      * 0.20 +   # speaking speed
        jitter_norm    * 0.15 +   # vocal tension
        pause_norm     * 0.10     # rushing (fewer pauses)
    )

    return round(float(score), 3)


# ════════════════════════════════════════════════
# EMOTION HINT FROM PROSODY
# ════════════════════════════════════════════════
def prosody_emotion_hint(features, stress_score):
    """
    Gives a rough emotion hint based purely on prosody.
    This is NOT a final label — it's a signal to combine with text.
    
    Returns: (hint, confidence, explanation)
    """

    pitch_mean  = features.get("pitch_mean", 0)
    pitch_std   = features.get("pitch_std", 0)
    energy_mean = features.get("energy_mean", 0)
    rate        = features.get("speaking_rate", 0)
    pauses      = features.get("pause_count", 0)

    # High arousal = angry or stressed
    if stress_score > 0.65:
        if pitch_std > 50 and energy_mean > 0.03:
            return "Angry/Stressed", 0.70, "high pitch variation + high energy"
        return "Stressed", 0.60, "high overall arousal"

    # Low arousal = sad or calm
    if stress_score < 0.25:
        if pauses > 3 and rate < 2:
            return "Sad/Distressed", 0.60, "slow speech + many pauses"
        return "Calm/Neutral", 0.65, "low arousal, normal speech"

    # Medium arousal = neutral or mild negative
    if 0.25 <= stress_score <= 0.45:
        return "Neutral", 0.55, "moderate arousal"

    # Medium-high = frustrated
    if 0.45 < stress_score <= 0.65:
        return "Frustrated", 0.55, "elevated arousal without extreme markers"

    return "Uncertain", 0.40, "mixed signals"


# ════════════════════════════════════════════════
# FULL EXTRACTION FOR ONE SEGMENT
# ════════════════════════════════════════════════
def extract_all_features(audio, sr, segment_id=""):
    """
    Runs all feature extractors on one audio segment.
    Returns a single dict with all features.
    """
    # Make sure audio is float32 mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    # Skip if too short or silent
    duration = len(audio) / sr
    rms = np.sqrt(np.mean(audio ** 2))

    if duration < 1.0 or rms < 0.005:
        return None

    # Extract all feature groups
    pitch    = extract_pitch_features(audio, sr)
    energy   = extract_energy_features(audio, sr)
    rate     = extract_speaking_rate(audio, sr)
    mfcc     = extract_mfcc_features(audio, sr)
    jitter   = extract_jitter_shimmer(audio, sr)

    # Combine all features
    all_features = {
        "segment_id": segment_id,
        "duration":   round(duration, 2),
        **pitch,
        **energy,
        **rate,
        **jitter,
        **mfcc,
    }

    # Compute derived scores
    stress_score = compute_tonal_stress_score(all_features)
    hint, hint_conf, hint_reason = prosody_emotion_hint(all_features, stress_score)

    all_features["tonal_stress_score"] = stress_score
    all_features["prosody_hint"]       = hint
    all_features["prosody_confidence"] = hint_conf
    all_features["prosody_reason"]     = hint_reason

    return all_features


# ════════════════════════════════════════════════
# PROCESS FULL CALL FILE
# ════════════════════════════════════════════════
def extract_prosody_from_call(audio_path, window_sec=10):
    """
    Splits a call into windows and extracts prosody for each.
    Saves results to evaluation/prosody_features.csv
    """
    import csv

    print(f"\nExtracting prosody from: {audio_path}")

    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    # Resample if needed
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        sr = 16000

    window_samples = int(window_sec * sr)
    total_samples  = len(audio)
    call_name      = os.path.basename(audio_path).replace(".wav", "")
    n_windows      = int(np.ceil(total_samples / window_samples))

    print(f"Duration: {total_samples/sr:.1f}s | Windows: {n_windows}")
    print()

    results = []
    print(f"{'WIN':<5} {'TIME':<14} {'PITCH_MEAN':>10} {'PITCH_STD':>10} "
          f"{'ENERGY':>10} {'RATE':>8} {'STRESS':>8} {'HINT':<20}")
    print("-" * 90)

    for i in range(n_windows):
        start  = i * window_samples
        end    = min(start + window_samples, total_samples)
        chunk  = audio[start:end]
        start_t = start / sr
        end_t   = end / sr
        seg_id  = f"{call_name}_w{i+1}"

        features = extract_all_features(chunk, sr, seg_id)

        if features is None:
            print(f"{i+1:<5} {start_t:.0f}s-{end_t:.0f}s   [SILENCE/TOO SHORT]")
            continue

        features["call"]  = call_name
        features["start"] = round(start_t, 1)
        features["end"]   = round(end_t, 1)

        results.append(features)

        print(f"{i+1:<5} {start_t:.0f}s-{end_t:.0f}s   "
              f"{features['pitch_mean']:>10.1f} "
              f"{features['pitch_std']:>10.1f} "
              f"{features['energy_mean']:>10.5f} "
              f"{features['speaking_rate']:>8.2f} "
              f"{features['tonal_stress_score']:>8.3f} "
              f"{features['prosody_hint']:<20}")

    # Save to CSV
    os.makedirs("evaluation", exist_ok=True)
    output_path = f"evaluation/{call_name}_prosody.csv"

    if results:
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved to: {output_path}")

    # Summary
    if results:
        scores  = [r["tonal_stress_score"] for r in results]
        hints   = [r["prosody_hint"] for r in results]
        print(f"\nPROSODY SUMMARY")
        print(f"  Mean stress score: {np.mean(scores):.3f}")
        print(f"  Max stress score:  {np.max(scores):.3f}")
        print(f"  Hint breakdown:")
        from collections import Counter
        for hint, count in Counter(hints).most_common():
            print(f"    {hint}: {count}")

    return results


# ════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════
if __name__ == "__main__":
    if len(sys.argv) > 1:
        audio_path = sys.argv[1]
    else:
        # Default: run on first cleaned caller file found
        import glob
        files = sorted(glob.glob("data/processed_calls/*_caller_clean.wav"))
        if not files:
            print("No cleaned caller files found")
            print("Run split_channels.py and preprocess_audio.py first")
            sys.exit(1)
        audio_path = files[0]
        print(f"No file specified, using: {audio_path}")

    extract_prosody_from_call(audio_path)
