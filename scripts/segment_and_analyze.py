# segment_and_analyze.py
# Takes a full call recording, splits it into 10-second windows,
# skips silent/pause/filler/garbled segments,
# and runs the full pipeline on each valid window

import os
import sys
import json
import numpy as np
import soundfile as sf
import torch
import vosk
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, "scripts")
from post_processing import process_prediction

# ════════════════════════════════════════════════
# SETTINGS
# ════════════════════════════════════════════════
AUDIO_PATH     = "data/raw_calls/test_recording.wav"
WINDOW_SEC     = 10
SILENCE_THRESH = 0.015
MIN_WORDS      = 3
MODEL_DIR      = "models"

FILLER_WORDS = [
    "أي", "آه", "اه", "أه", "اهه", "مم", "هم", "إي",
    "ايه", "أيه", "آلو", "الو", "اي", "أيا", "ها", "هاه",
    "أها", "اها", "يزي", "وا", "آ", "أ"
]

# ════════════════════════════════════════════════
# LOAD MODELS
# ════════════════════════════════════════════════
def load_models():
    print("Loading models...")

    # Find Vosk model
    model_path = None
    for folder in os.listdir(MODEL_DIR):
        if folder.startswith("vosk-model") and os.path.isdir(os.path.join(MODEL_DIR, folder)):
            model_path = os.path.join(MODEL_DIR, folder)
            break
    if not model_path:
        print("ERROR: Vosk model not found in models/")
        sys.exit(1)

    vosk.SetLogLevel(-1)
    asr_model = vosk.Model(model_path)
    print(f"  ASR loaded: {model_path}")

    # Load TuniBert
    device = 0 if torch.cuda.is_available() else -1
    tokenizer = AutoTokenizer.from_pretrained("AhmedBou/TuniBert")
    emotion_model = AutoModelForSequenceClassification.from_pretrained(
        "AhmedBou/TuniBert", weights_only=False
    )
    classifier = pipeline(
        "text-classification",
        model=emotion_model,
        tokenizer=tokenizer,
        device=device
    )
    print(f"  Emotion model loaded ({'GPU' if device == 0 else 'CPU'})")
    return asr_model, classifier

# ════════════════════════════════════════════════
# SPLIT AUDIO INTO WINDOWS
# ════════════════════════════════════════════════
def split_into_windows(audio_path, window_sec):
    audio, sr = sf.read(audio_path)

    # Convert stereo to mono
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    window_samples = int(window_sec * sr)
    total_samples  = len(audio)
    total_duration = total_samples / sr

    print(f"\nAudio info:")
    print(f"  File:        {audio_path}")
    print(f"  Duration:    {total_duration:.1f} seconds")
    print(f"  Sample rate: {sr}Hz")
    print(f"  Windows:     {int(np.ceil(total_samples / window_samples))} x {window_sec}s")

    windows = []
    start = 0
    while start < total_samples:
        end   = min(start + window_samples, total_samples)
        chunk = audio[start:end]
        windows.append((start / sr, end / sr, chunk, sr))
        start = end

    return windows

# ════════════════════════════════════════════════
# SILENCE CHECK
# ════════════════════════════════════════════════
def is_silent(audio_chunk, threshold=SILENCE_THRESH):
    """
    RMS = Root Mean Square = average loudness.
    Below threshold means nobody is speaking.
    """
    rms = np.sqrt(np.mean(audio_chunk ** 2))
    return rms < threshold, round(float(rms), 5)

# ════════════════════════════════════════════════
# FILLER CHECK
# ════════════════════════════════════════════════
def is_filler(transcript, min_real_words=MIN_WORDS):
    """
    Checks if the segment contains only filler/backchannels
    like 'أي أي أي' with no real content words.
    """
    words = transcript.split()
    non_filler = [w for w in words if w not in FILLER_WORDS]
    return len(non_filler) < min_real_words, len(non_filler)

# ════════════════════════════════════════════════
# GARBLED CHECK
# ════════════════════════════════════════════════
def is_garbled(transcript, min_arabic_ratio=0.5):
    """
    Checks if the transcription is mostly non-Arabic characters,
    which indicates ASR noise/garbling.
    Arabic unicode range: 0x0600 to 0x06FF
    """
    clean = transcript.replace(" ", "")
    if not clean:
        return True, 0.0
    arabic_chars = sum(1 for c in clean if '\u0600' <= c <= '\u06FF')
    ratio = arabic_chars / len(clean)
    return ratio < min_arabic_ratio, round(ratio, 2)

# ════════════════════════════════════════════════
# TRANSCRIBE ONE WINDOW
# ════════════════════════════════════════════════
def transcribe_window(audio_chunk, sample_rate, asr_model):
    """
    Converts numpy audio chunk to 16-bit PCM bytes
    and runs Vosk ASR on it.
    """
    audio_int16 = (audio_chunk * 32767).astype(np.int16)
    audio_bytes  = audio_int16.tobytes()

    rec = vosk.KaldiRecognizer(asr_model, sample_rate)
    rec.SetWords(False)
    rec.AcceptWaveform(audio_bytes)
    result = json.loads(rec.FinalResult())
    return result.get("text", "").strip()

# ════════════════════════════════════════════════
# MAIN PIPELINE
# ════════════════════════════════════════════════
def analyze_call(audio_path, asr_model=None, classifier=None):
    if asr_model is None or classifier is None:
        asr_model, classifier = load_models()
    windows = split_into_windows(audio_path, WINDOW_SEC)

    results  = []
    skipped  = []

    print(f"\n{'='*72}")
    print(f"{'#':<4} {'TIME':<15} {'TRANSCRIPT':<32} {'EMOTION':<12} {'CONF'}")
    print(f"{'='*72}")

    emoji_map = {
        "Negative":  "🔴",
        "Positive":  "🟢",
        "Neutral":   "🟡",
        "Uncertain": "⚪"
    }

    for i, (start_time, end_time, chunk, sr) in enumerate(windows):
        n          = i + 1
        time_label = f"{start_time:.0f}s-{end_time:.0f}s"

        # ── 1. Silence check ──
        silent, rms = is_silent(chunk)
        if silent:
            print(f"{n:<4} {time_label:<15} {'[SILENCE/PAUSE]':<32} {'---':<12} rms:{rms}")
            skipped.append({"window": n, "reason": "silence", "rms": rms})
            results.append({
                "window": n, "start": start_time, "end": end_time,
                "status": "silence", "transcript": "", "emotion": None, "confidence": None
            })
            continue

        # ── 2. Transcribe ──
        transcript = transcribe_window(chunk, sr, asr_model)

        # ── 3. Empty transcript check ──
        if not transcript:
            print(f"{n:<4} {time_label:<15} {'[NO SPEECH]':<32} {'---':<12}")
            skipped.append({"window": n, "reason": "no_speech"})
            results.append({
                "window": n, "start": start_time, "end": end_time,
                "status": "no_speech", "transcript": "", "emotion": None, "confidence": None
            })
            continue

        # ── 4. Garbled ASR check ──
        garbled, arabic_ratio = is_garbled(transcript)
        if garbled:
            print(f"{n:<4} {time_label:<15} {'[GARBLED ASR]':<32} {'---':<12} arabic:{arabic_ratio}")
            skipped.append({"window": n, "reason": "garbled", "transcript": transcript})
            results.append({
                "window": n, "start": start_time, "end": end_time,
                "status": "garbled", "transcript": transcript, "emotion": None, "confidence": None
            })
            continue

        # ── 5. Filler check ──
        filler, real_word_count = is_filler(transcript)
        if filler:
            print(f"{n:<4} {time_label:<15} {('[FILLER] ' + transcript)[:32]:<32} {'---':<12} real_words:{real_word_count}")
            skipped.append({"window": n, "reason": "filler", "transcript": transcript})
            results.append({
                "window": n, "start": start_time, "end": end_time,
                "status": "filler", "transcript": transcript, "emotion": None, "confidence": None
            })
            continue

        # ── 6. Run emotion detection ──
        raw_result = classifier(transcript)[0]
        processed  = process_prediction(transcript, raw_result['label'], raw_result['score'])

        emotion    = processed['final_label']
        confidence = processed['final_confidence']
        rule       = processed['rule_applied']
        emoji      = emoji_map.get(emotion, "⚪")

        short_transcript = transcript[:30] + ".." if len(transcript) > 30 else transcript
        rule_note = f"  ← {rule}" if rule != "none" else ""

        print(f"{n:<4} {time_label:<15} {short_transcript:<32} {emoji} {emotion:<10} {confidence}%{rule_note}")

        results.append({
            "window":     n,
            "start":      round(start_time, 1),
            "end":        round(end_time, 1),
            "status":     "analyzed",
            "transcript": transcript,
            "emotion":    emotion,
            "confidence": confidence,
            "rule":       rule
        })

    # ════════════════════════════════════════════
    # SUMMARY
    # ════════════════════════════════════════════
    analyzed  = [r for r in results if r["status"] == "analyzed"]
    skipped_r = [r for r in results if r["status"] != "analyzed"]

    print(f"\n{'='*72}")
    print(f"CALL SUMMARY")
    print(f"{'='*72}")
    print(f"Total windows:     {len(results)}")
    print(f"Analyzed:          {len(analyzed)}")
    print(f"Skipped:           {len(skipped_r)}")

    if skipped_r:
        from collections import Counter
        reasons = Counter(r["status"] for r in skipped_r)
        for reason, count in reasons.items():
            print(f"  - {reason}: {count}")

    if analyzed:
        emotions = [r["emotion"] for r in analyzed]
        neg = emotions.count("Negative")
        pos = emotions.count("Positive")
        neu = emotions.count("Neutral")
        unc = emotions.count("Uncertain")
        total = len(analyzed)

        print(f"\nEmotion breakdown ({total} analyzed segments):")
        print(f"  🔴 Negative:  {neg} ({neg/total*100:.0f}%)")
        print(f"  🟢 Positive:  {pos} ({pos/total*100:.0f}%)")
        print(f"  🟡 Neutral:   {neu} ({neu/total*100:.0f}%)")
        print(f"  ⚪ Uncertain: {unc} ({unc/total*100:.0f}%)")

        dominant = max(
            ["Negative", "Positive", "Neutral"],
            key=lambda x: emotions.count(x)
        )

        # Overall call verdict
        print(f"\n{'='*72}")
        if neg / total >= 0.5:
            verdict = "⚠️  NEEDS ATTENTION — Majority negative sentiment"
        elif pos / total >= 0.5:
            verdict = "✅  RESOLVED — Majority positive sentiment"
        elif neu / total >= 0.5:
            verdict = "ℹ️   INFORMATIONAL — Mostly neutral queries"
        else:
            verdict = f"📊  MIXED — Dominant: {dominant}"
        print(f"Overall verdict: {verdict}")

    # Save full results to JSON
    output_path = "outputs/baseline/call_analysis.json"
    os.makedirs("outputs/baseline", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {output_path}")

    return results


# ════════════════════════════════════════════════
# ENTRY POINT
# ════════════════════════════════════════════════
if __name__ == "__main__":
    if len(sys.argv) > 1:
        AUDIO_PATH = sys.argv[1]
    print(f"Analyzing: {AUDIO_PATH}")
    analyze_call(AUDIO_PATH)
