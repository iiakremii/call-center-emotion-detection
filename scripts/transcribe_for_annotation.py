"""
transcribe_for_annotation.py
─────────────────────────────────────────────────────────────────────────────
Transcribes every *_caller_clean.wav in data/processed_calls/ with Whisper
Tunisian + TuniBERT sentiment, then saves results in the exact format that
annotate.py expects (outputs/baseline/<call_name>_results.json).

Run once before annotate.py:
    python scripts/transcribe_for_annotation.py

Output per call (outputs/baseline/<name>_results.json):
[
  {
    "window":     1,
    "start":      0.0,
    "end":        10.0,
    "status":     "analyzed",       ← or "skipped_silence" / "skipped_hallucination"
    "transcript": "...",
    "emotion":    "Negative",
    "confidence": 87
  },
  ...
]
─────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import glob
import time
import datetime

# ── Suppress noisy HuggingFace/tokenizer warnings ────────────────────────────
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import soundfile as sf
from scipy.signal import butter, filtfilt

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

CALLS_DIR   = os.path.join(PROJECT_ROOT, "data", "processed_calls")
OUTPUT_DIR  = os.path.join(PROJECT_ROOT, "outputs", "baseline")
os.makedirs(OUTPUT_DIR, exist_ok=True)

WHISPER_MODEL_ID = "TuniSpeech-AI/whisper-tunisian-dialect"
TUNIBERT_PATH    = "AhmedBou/TuniBert"

SAMPLE_RATE    = 16000
WINDOW_SEC     = 10
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SEC

# ── Backchannel / closing word sets (copied from demo.py) ─────────────────────
BACKCHANNEL_WORDS = {
    "اي", "ايه", "اوه", "اوكي", "اوك", "واخا", "نعم", "آه", "اه",
    "باهي", "داكور", "هيا", "هاه", "ها", "لا", "او", "يو", "اوي",
    "هه", "اهه", "يعني", "معناها", "هاكا", "هكا", "هكى",
}
CLOSING_WORDS = {
    "باهي", "باهية", "باسلامة", "داكور", "اوكي", "سلامة", "وداعا",
    "مع السلامة", "شكرا", "يعيشك", "بسلامة", "تو", "عاود", "تكلمني",
    "اي داتور",
}
QUESTION_WORDS = [
    "كيفاش", "قداش", "وقتاش", "شنوا", "شكون", "علاش", "فين", "كيف",
    "متى", "ماذا", "من", "أين", "لماذا", "كيف", "نحب نسأل", "عندي سؤال"
]
NEGATED_POSITIVES = [
    "ما عادش", "تحل", "صلح", "ولى", "راني نحب", "بغيت"
]
POSITIVE_INDICATORS = [
    "شكرا", "برشا", "مزيان", "واخا", "عيشك", "يعيشك", "بركاللا"
]
LABEL_MAP = {"LABEL_0": "Neutral", "LABEL_1": "Positive", "LABEL_2": "Negative"}


# ══════════════════════════════════════════════════════════════════════════════
#  TERMINAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _c(text, code): return f"\033[{code}m{text}\033[0m"
def info(m):    print(_c(f"   {m}", "97"))
def step(m):    print(_c(f"   →  {m}", "96"))
def ok(m):      print(_c(f"   ✔  {m}", "92"))
def warn(m):    print(_c(f"   ⚠  {m}", "93"))
def err(m):     print(_c(f"   ✘  {m}", "91"))
def hdr(m):     print(_c(f"\n▶  {m}\n" + "─"*50, "1"))


# ══════════════════════════════════════════════════════════════════════════════
#  AUDIO PREPROCESSING  (identical to demo.py)
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_audio(wav_path):
    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]
    b, a  = butter(4, 80 / (sr / 2), btype="high")
    audio = filtfilt(b, a, audio).astype(np.float32)
    peak  = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95
    return audio, sr


# ══════════════════════════════════════════════════════════════════════════════
#  WHISPER LOAD + TRANSCRIBE  (identical to demo.py)
# ══════════════════════════════════════════════════════════════════════════════

_whisper_model     = None
_whisper_processor = None
_whisper_device    = None
_whisper_dtype     = None
_whisper_loaded    = False


def load_whisper():
    global _whisper_model, _whisper_processor
    global _whisper_device, _whisper_dtype, _whisper_loaded
    if _whisper_loaded:
        return _whisper_model, _whisper_processor
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        _whisper_device = "cuda" if torch.cuda.is_available() else "cpu"
        _whisper_dtype  = torch.float16 if _whisper_device == "cuda" else torch.float32

        _whisper_processor = AutoProcessor.from_pretrained(WHISPER_MODEL_ID)
        _whisper_model     = AutoModelForSpeechSeq2Seq.from_pretrained(
            WHISPER_MODEL_ID,
            torch_dtype=_whisper_dtype,
            low_cpu_mem_usage=True,
        ).to(_whisper_device)
        _whisper_model.eval()
        _whisper_loaded = True
        ok(f"Whisper Tunisian loaded ({_whisper_device.upper()})")
        return _whisper_model, _whisper_processor
    except Exception as e:
        warn(f"Whisper failed to load: {e}")
        _whisper_loaded = True
        return None, None


def transcribe_segment(audio_float32, whisper_model, whisper_processor):
    """Exact copy of demo.py transcribe_segment() with 3-layer hallucination filter."""
    if whisper_model is None or whisper_processor is None:
        return ""
    try:
        import torch
        inputs = whisper_processor(
            audio_float32,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            truncation=False,
            padding="longest",
            return_attention_mask=True,
        )
        input_features = inputs.input_features.to(_whisper_device, dtype=_whisper_dtype)
        attention_mask = inputs.attention_mask.to(_whisper_device)
        forced_decoder_ids = whisper_processor.get_decoder_prompt_ids(
            language="arabic", task="transcribe",
        )
        with torch.no_grad():
            predicted_ids = whisper_model.generate(
                input_features,
                attention_mask=attention_mask,
                forced_decoder_ids=forced_decoder_ids,
                return_timestamps=True,
                condition_on_prev_tokens=False,
                no_repeat_ngram_size=3,
                temperature=0.0,
                compression_ratio_threshold=2.4,
            )
        text   = whisper_processor.batch_decode(predicted_ids, skip_special_tokens=True)
        result = " ".join(text).strip()

        # ── 3-layer post-decode hallucination filter ──────────────────────
        if result:
            words = result.split()
            if len(words) >= 6:
                # Check 1: exact consecutive repeat > 6 times
                max_run = cur_run = 1
                for j in range(1, len(words)):
                    cur_run = cur_run + 1 if words[j] == words[j-1] else 1
                    max_run = max(max_run, cur_run)
                if max_run > 6:
                    return ""

                # Check 2: stem-variation loop (باهية/باهيتها/...)
                if len(words) > 15:
                    stems = [w[:4] for w in words if len(w) >= 4]
                    if stems:
                        from collections import Counter
                        top_stem, top_count = Counter(stems).most_common(1)[0]
                        if top_count / len(stems) > 0.50:
                            return ""

                # Check 3: unique-word ratio
                if len(words) > 10 and len(set(words)) / len(words) < 0.25:
                    return ""
        return result
    except Exception:
        return ""


# ══════════════════════════════════════════════════════════════════════════════
#  TUNIBERT LOAD + CLASSIFY  (identical to demo.py)
# ══════════════════════════════════════════════════════════════════════════════

_tunibert_pipeline = None
_tunibert_loaded   = False


def load_tunibert():
    global _tunibert_pipeline, _tunibert_loaded
    if _tunibert_loaded:
        return _tunibert_pipeline
    try:
        import torch
        from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

        tokenizer = AutoTokenizer.from_pretrained(TUNIBERT_PATH)
        model     = AutoModelForSequenceClassification.from_pretrained(
            TUNIBERT_PATH, weights_only=False
        )
        device = 0 if torch.cuda.is_available() else -1
        _tunibert_pipeline = pipeline(
            "text-classification", model=model, tokenizer=tokenizer,
            device=device, top_k=None
        )
        _tunibert_loaded = True
        ok(f"TuniBert loaded ({'GPU' if device == 0 else 'CPU'})")
        return _tunibert_pipeline
    except Exception as e:
        warn(f"TuniBert failed to load: {e}")
        _tunibert_loaded = True
        return None


def apply_post_processing(text, raw_label, scores_dict, confidence):
    THRESHOLD  = 0.85
    text_lower = text.lower() if text else ""
    for q in QUESTION_WORDS:
        if q in text_lower:
            return "Neutral", "rule1_question"
    if raw_label == "Negative":
        for phrase in NEGATED_POSITIVES:
            if phrase in text_lower:
                return "Positive", "rule2_negated_positive"
    if confidence < THRESHOLD:
        for phrase in POSITIVE_INDICATORS:
            if phrase in text_lower:
                return "Positive", "rule3_positive_indicator"
    return raw_label, "model"


def classify_text(text, pipe):
    """Exact copy of demo.py classify_text() with all 3 guards."""
    if pipe is None or not text or len(text.strip()) < 3:
        return None, None

    words       = [w for w in text.strip().split() if w]
    meaningful  = [w for w in words if w not in BACKCHANNEL_WORDS]

    # Guard 1: pure backchannel → Neutral
    if len(meaningful) <= 2:
        return "Neutral", 1.0

    try:
        results    = pipe(text[:512])[0]
        scores     = {r["label"]: r["score"] for r in results}
        top        = max(results, key=lambda x: x["score"])
        raw_label  = LABEL_MAP.get(top["label"], top["label"])
        confidence = top["score"]

        # Guard 2: short + Negative + low confidence → demote
        if raw_label == "Negative" and len(meaningful) < 5 and confidence < 0.95:
            return "Neutral", scores.get("LABEL_0", 0.5)

        # Guard 3: post-processing rules
        final_label, _ = apply_post_processing(text, raw_label, scores, confidence)
        return final_label, confidence

    except Exception:
        return None, None


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TRANSCRIPTION LOOP
# ══════════════════════════════════════════════════════════════════════════════

def transcribe_call(wav_path, whisper_model, whisper_processor, tunibert):
    """
    Process one caller_clean.wav → list of segment dicts for annotate.py.

    annotate.py expects each dict to have:
      window, start, end, status, transcript, emotion, confidence
    """
    audio_float, sr = preprocess_audio(wav_path)
    total_windows   = int(np.ceil(len(audio_float) / WINDOW_SAMPLES))
    results         = []

    for i in range(total_windows):
        s_samples = i * WINDOW_SAMPLES
        e_samples = min(s_samples + WINDOW_SAMPLES, len(audio_float))
        chunk     = audio_float[s_samples:e_samples]
        t_start   = round(i * WINDOW_SEC, 1)
        t_end     = round(t_start + (e_samples - s_samples) / sr, 1)

        # Skip near-silent
        rms_val = float(np.sqrt(np.mean(chunk ** 2)))
        if rms_val < 0.005:
            results.append({
                "window": i + 1,
                "start":  t_start,
                "end":    t_end,
                "status": "skipped_silence",
                "transcript": "",
                "emotion":    None,
                "confidence": None,
            })
            continue

        # ASR
        transcript = transcribe_segment(chunk, whisper_model, whisper_processor)

        # If hallucination filter zeroed the transcript, mark it
        if not transcript:
            results.append({
                "window": i + 1,
                "start":  t_start,
                "end":    t_end,
                "status": "skipped_hallucination",
                "transcript": "",
                "emotion":    None,
                "confidence": None,
            })
            continue

        # Sentiment (TuniBERT — no prosody/fusion needed for annotation ground truth)
        emotion, confidence = classify_text(transcript, tunibert)
        emotion     = emotion    or "Neutral"
        confidence  = confidence or 0.0

        results.append({
            "window":     i + 1,
            "start":      t_start,
            "end":        t_end,
            "status":     "analyzed",
            "transcript": transcript,
            "emotion":    emotion,
            # annotate.py reads auto_conf and displays it as a percentage
            "confidence": round(confidence * 100, 1),
        })

        step(f"  w{i+1:03d} [{t_start:6.1f}s]  {emotion:<10}  {transcript[:60]}")

    return results


def run():
    print()
    print(_c("═" * 62, "96"))
    print(_c("  🎙️  TRANSCRIBE FOR ANNOTATION  —  Whisper Tunisian", "1"))
    print(_c("═" * 62, "96"))
    print()

    wav_files = sorted(glob.glob(os.path.join(CALLS_DIR, "*_caller_clean.wav")))
    if not wav_files:
        err(f"No *_caller_clean.wav found in {CALLS_DIR}")
        sys.exit(1)

    info(f"Found {len(wav_files)} call(s) to transcribe:")
    for f in wav_files:
        info(f"  • {os.path.basename(f)}")

    # ── Check which calls already have a results JSON (skip unless --force) ──
    force = "--force" in sys.argv
    pending = []
    for wav_path in wav_files:
        call_name  = os.path.basename(wav_path).replace("_caller_clean.wav", "")
        out_path   = os.path.join(OUTPUT_DIR, f"{call_name}_results.json")
        if os.path.exists(out_path) and not force:
            warn(f"Already done (skipping): {call_name}  — use --force to redo")
        else:
            pending.append((wav_path, call_name, out_path))

    if not pending:
        ok("All calls already transcribed. Run with --force to redo.")
        return

    # ── Load models once ─────────────────────────────────────────────────────
    hdr("Loading Models")
    whisper_model, whisper_processor = load_whisper()
    tunibert = load_tunibert()

    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    # ── Process each pending call ────────────────────────────────────────────
    t0_total = time.time()

    for idx, (wav_path, call_name, out_path) in enumerate(pending, 1):
        hdr(f"[{idx}/{len(pending)}]  {call_name}")
        t0 = time.time()

        try:
            segments = transcribe_call(
                wav_path, whisper_model, whisper_processor, tunibert
            )
        except Exception as e:
            err(f"Failed on {call_name}: {e}")
            import traceback; traceback.print_exc()
            continue

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)

        elapsed  = time.time() - t0
        analyzed = sum(1 for s in segments if s["status"] == "analyzed")
        skipped  = len(segments) - analyzed
        ok(f"Saved {out_path}")
        ok(f"  {analyzed} analyzed  |  {skipped} skipped  |  {elapsed:.1f}s")

    total_elapsed = time.time() - t0_total
    print()
    print(_c("═" * 62, "96"))
    ok(f"All done in {total_elapsed:.1f}s")
    info(f"Output dir: {OUTPUT_DIR}")
    info("You can now run:  python scripts/annotate.py")
    print(_c("═" * 62, "96"))
    print()


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print()
        warn("Interrupted.")
        sys.exit(0)
    except Exception as e:
        err(f"Fatal: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)