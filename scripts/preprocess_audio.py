# preprocess_audio.py
# Preprocesses audio files before ASR:
#   1. Resample to 16kHz (ASR requirement)
#   2. Normalize volume
#   3. Remove background noise
#   4. Apply high-pass filter (removes low frequency hum)
#   5. Trim silence from edges
#   6. Save cleaned file ready for ASR
#
# Run AFTER split_channels.py, BEFORE segment_and_analyze.py

import os
import sys
import numpy as np
import soundfile as sf
import librosa
import noisereduce as nr
from scipy.signal import butter, filtfilt

# ════════════════════════════════════════════════
# SETTINGS
# ════════════════════════════════════════════════
TARGET_SR        = 16000   # ASR model requirement
NOISE_REDUCE     = True    # remove background noise
HIGH_PASS_FILTER = True    # remove low frequency hum (50/60Hz electrical noise)
HIGH_PASS_CUTOFF = 80      # Hz — cut everything below this frequency
NORMALIZE        = True    # normalize volume to consistent level
TRIM_SILENCE     = True    # trim silence from start and end
TRIM_DB          = 20      # silence threshold in dB for trimming

# ════════════════════════════════════════════════
# STEP 1 — RESAMPLE
# ════════════════════════════════════════════════
def resample(audio, orig_sr, target_sr=TARGET_SR):
    """
    Converts audio to target sample rate.
    ASR model strictly needs 16000Hz.
    If your recording is 8000Hz (telephone) or 44100Hz (mic),
    this fixes it.
    """
    if orig_sr == target_sr:
        return audio, target_sr
    resampled = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    return resampled, target_sr

# ════════════════════════════════════════════════
# STEP 2 — HIGH PASS FILTER
# ════════════════════════════════════════════════
def high_pass_filter(audio, sr, cutoff=HIGH_PASS_CUTOFF):
    """
    Removes low frequency noise like electrical hum, 
    microphone rumble, and air conditioning.
    Human voice is 85Hz-255Hz fundamental, so cutting below 80Hz
    removes noise without affecting speech.
    """
    nyquist = sr / 2
    normal_cutoff = cutoff / nyquist
    b, a = butter(5, normal_cutoff, btype='high', analog=False)
    filtered = filtfilt(b, a, audio)
    return filtered.astype(np.float32)

# ════════════════════════════════════════════════
# STEP 3 — NOISE REDUCTION
# ════════════════════════════════════════════════
def reduce_noise(audio, sr):
    """
    Uses spectral subtraction to reduce background noise.
    noisereduce library estimates noise profile from the signal
    and subtracts it.
    
    Works best on consistent background noise like:
    - Office background noise
    - Air conditioning hum
    - Call center background chatter
    
    Less effective on:
    - Sudden bursts of noise
    - Music in background
    - Very dynamic environments
    """
    reduced = nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=False,    # non-stationary for varying call center noise
        prop_decrease=0.75,  # reduce noise by 75% — aggressive but not destructive
    )
    return reduced.astype(np.float32)

# ════════════════════════════════════════════════
# STEP 4 — NORMALIZE VOLUME
# ════════════════════════════════════════════════
def normalize_volume(audio, target_db=-20.0):
    """
    Normalizes audio to a consistent loudness level.
    
    Why this matters:
    - Quiet recordings cause ASR to miss words
    - Very loud recordings cause distortion
    - Consistent volume = consistent ASR performance
    
    target_db=-20 is a safe level that avoids clipping
    while being loud enough for clear recognition.
    """
    # Calculate current RMS energy in dB
    rms = np.sqrt(np.mean(audio ** 2))
    if rms == 0:
        return audio  # silence — nothing to normalize

    current_db = 20 * np.log10(rms)
    gain_db     = target_db - current_db
    gain_linear = 10 ** (gain_db / 20)

    normalized = audio * gain_linear

    # Prevent clipping — cap at ±1.0
    max_val = np.max(np.abs(normalized))
    if max_val > 1.0:
        normalized = normalized / max_val * 0.99

    return normalized.astype(np.float32)

# ════════════════════════════════════════════════
# STEP 5 — TRIM EDGE SILENCE
# ════════════════════════════════════════════════
def trim_silence(audio, sr, top_db=TRIM_DB):
    """
    Removes silence from the very beginning and end of the file.
    This doesn't affect silence in the middle of the call —
    only cleans up dead air at start and end.
    """
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db)
    return trimmed.astype(np.float32)

# ════════════════════════════════════════════════
# STEP 6 — QUALITY REPORT
# ════════════════════════════════════════════════
def quality_report(audio_before, audio_after, sr):
    """
    Computes basic quality metrics before and after processing.
    Useful for verifying preprocessing actually helped.
    """
    def rms_db(audio):
        rms = np.sqrt(np.mean(audio ** 2))
        return 20 * np.log10(rms) if rms > 0 else -100

    def snr_estimate(audio):
        # Simple SNR estimate: ratio of signal to noise floor
        sorted_energy = np.sort(np.abs(audio))
        noise_floor   = np.mean(sorted_energy[:int(len(sorted_energy) * 0.1)])
        signal_level  = np.mean(sorted_energy[int(len(sorted_energy) * 0.9):])
        if noise_floor == 0:
            return 99.0
        return 20 * np.log10(signal_level / noise_floor)

    print(f"  Quality report:")
    print(f"    Duration before: {len(audio_before)/sr:.2f}s → after: {len(audio_after)/sr:.2f}s")
    print(f"    RMS level before: {rms_db(audio_before):.1f}dB → after: {rms_db(audio_after):.1f}dB")
    print(f"    SNR estimate before: {snr_estimate(audio_before):.1f}dB → after: {snr_estimate(audio_after):.1f}dB")

# ════════════════════════════════════════════════
# MAIN PREPROCESSING FUNCTION
# ════════════════════════════════════════════════
def preprocess_audio(input_path, output_path=None):
    """
    Full preprocessing pipeline for one audio file.
    Applies all steps in sequence.
    """
    print(f"\nPreprocessing: {input_path}")

    # Load audio
    audio, sr = sf.read(input_path)

    # Convert to mono if needed (safety check)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
        print("  Converted to mono")

    audio = audio.astype(np.float32)
    audio_original = audio.copy()

    # ── Step 1: Resample ──
    audio, sr = resample(audio, sr)
    print(f"  Resampled to {sr}Hz")

    # ── Step 2: High pass filter ──
    if HIGH_PASS_FILTER:
        audio = high_pass_filter(audio, sr)
        print(f"  High-pass filter applied (cutoff: {HIGH_PASS_CUTOFF}Hz)")

    # ── Step 3: Noise reduction ──
    if NOISE_REDUCE:
        print("  Reducing noise... (this may take a moment)")
        audio = reduce_noise(audio, sr)
        print("  Noise reduction done")

    # ── Step 4: Normalize volume ──
    if NORMALIZE:
        audio = normalize_volume(audio)
        print("  Volume normalized to -20dB")

    # ── Step 5: Trim silence ──
    if TRIM_SILENCE:
        before_len = len(audio)
        audio = trim_silence(audio, sr)
        trimmed_sec = (before_len - len(audio)) / sr
        print(f"  Trimmed {trimmed_sec:.2f}s of edge silence")

    # Quality report
    quality_report(audio_original, audio, sr)

    # Save output
    if output_path is None:
        base     = os.path.splitext(input_path)[0]
        output_path = base + "_clean.wav"

    sf.write(output_path, audio, sr)
    print(f"  Saved to: {output_path}")

    return output_path


# ════════════════════════════════════════════════
# BATCH PROCESSING
# ════════════════════════════════════════════════
def preprocess_all(processed_calls_dir="data/processed_calls"):
    """
    Preprocesses all caller channel files in processed_calls folder.
    Looks for files ending in _caller.wav
    Saves cleaned versions as _caller_clean.wav
    """
    output_dir = "data/processed_calls"
    os.makedirs(output_dir, exist_ok=True)

    # Find all caller channel files
    caller_files = [
        f for f in os.listdir(processed_calls_dir)
        if f.endswith("_caller.wav")
    ]

    if not caller_files:
        print(f"No caller files found in {processed_calls_dir}")
        print("Run split_channels.py first")
        return []

    print(f"Found {len(caller_files)} caller files to preprocess")
    print("="*55)

    cleaned_files = []
    for f in sorted(caller_files):
        input_path  = os.path.join(processed_calls_dir, f)
        output_name = f.replace("_caller.wav", "_caller_clean.wav")
        output_path = os.path.join(output_dir, output_name)

        cleaned_path = preprocess_audio(input_path, output_path)
        cleaned_files.append(cleaned_path)

    print(f"\n{'='*55}")
    print(f"Done. {len(cleaned_files)} files preprocessed.")
    print("\nClean files ready for ASR:")
    for f in cleaned_files:
        print(f"  {f}")

    return cleaned_files


# ════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Single file mode
        input_path = sys.argv[1]
        base       = os.path.splitext(input_path)[0]
        output_path = base + "_clean.wav"
        preprocess_audio(input_path, output_path)
    else:
        # Batch mode — all caller files
        preprocess_all()
