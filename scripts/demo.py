"""
=============================================================
  Multimodal Emotion Detection — Final Demo Script
  PFE 2025 | Tunisian Call Center Emotion Analysis
=============================================================
Usage:
    python scripts/demo.py

The script will ask whether to:
  (1) Analyze an existing audio file (.wav or .ulaw/.pcm)
  (2) Record from the microphone and analyze

Output:
  - Live segment-by-segment results in terminal
  - Full JSON report saved to outputs/demo_report_<timestamp>.json
=============================================================
"""

import os
import sys
import json
import time
import shutil
import datetime
import subprocess
import tempfile
import threading
import argparse

# ── Force UTF-8 stdout/stderr so Unicode symbols (▶ ✔ ✘ 😊) print correctly
# on Windows terminals that default to cp1252.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# ── Suppress noisy HuggingFace/tokenizer warnings ─────────────────────────────
# TRANSFORMERS_OFFLINE disabled — NLI tokenizer needs to resolve from cache
# using protobuf/sentencepiece; setting offline=1 blocks that resolution.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import soundfile as sf
import sounddevice as sd

# ── Project root (one level up from scripts/) ─────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# ── Paths ──────────────────────────────────────────────────────────────────────
WHISPER_MODEL_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
TUNIBERT_PATH    = "AhmedBou/TuniBert"
NLI_MODEL_ID     = "joeddav/xlm-roberta-large-xnli"
OUTPUTS_DIR      = os.path.join(PROJECT_ROOT, "outputs")
TEMP_DIR         = os.path.join(PROJECT_ROOT, "outputs", "demo_temp")

os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(TEMP_DIR,    exist_ok=True)

# ── Constants ──────────────────────────────────────────────────────────────────
SAMPLE_RATE    = 16000
WINDOW_SEC     = 10
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SEC
MIC_SAMPLERATE = 16000

# ── Whisper initial prompt ─────────────────────────────────────────────────────
# Primes Whisper with call-center context so it biases toward Tunisian dialect
# vocabulary and code-switching patterns instead of MSA or other Arabic dialects.
WHISPER_INITIAL_PROMPT = (
    "مركز اتصال تونسي. حديث بالدارجة التونسية مع بعض الكلمات الفرنسية. "
    "كلام عن فواتير، اشتراكات، شكاوى، وخدمة الزبائن."
)

# ── Known faster-whisper Arabic hallucination patterns ────────────────────────
# On near-silent segments (caller quiet, only agent audible) the model emits
# YouTube-style Arabic boilerplate or echoes the initial prompt. Substring match.
HALLUCINATIONS = {
    "اشتركوا في القناة", "شكرا للمشاهدة", "ترجمة نانسي قنقر",
    "اشتراك في القناة", "اشتراك لكم في",
    # initial-prompt echoes that still slip through:
    "مع بعض الكلمات الفرنسية", "حديث بالدارجة التونسية",
    "مركز اتصال تونسية", "كلام عن فواتير", "موسيقى",
}

# ── NLI settings ──────────────────────────────────────────────────────────────
# Hypothesis used for zero-shot complaint detection.
# Written in Arabic so XLM-RoBERTa cross-lingual transfer works optimally.
NLI_HYPOTHESIS       = "هذا الشخص يقدم شكوى أو يعبر عن استياء"   # "this person is complaining or expressing dissatisfaction"
NLI_ENTAIL_THRESHOLD = 0.50   # entailment score above this → complaint → Negative
NLI_MIN_WORDS        = 5      # skip NLI on very short segments (not enough context)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — TERMINAL UI HELPERS
# ══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "reset":   "\033[0m",
    "bold":    "\033[1m",
    "cyan":    "\033[96m",
    "green":   "\033[92m",
    "yellow":  "\033[93m",
    "red":     "\033[91m",
    "magenta": "\033[95m",
    "white":   "\033[97m",
    "gray":    "\033[90m",
}

EMOTION_COLORS = {
    "Positive": "green",
    "Neutral":  "cyan",
    "Negative": "red",
}

EMOTION_ICONS = {
    "Positive": "😊",
    "Neutral":  "😐",
    "Negative": "😠",
}

def c(text, color):
    return f"{COLORS.get(color, '')}{text}{COLORS['reset']}"

def banner():
    print()
    print(c("═" * 62, "cyan"))
    print(c("  🎙️  MULTIMODAL EMOTION DETECTION  —  Tunisian Call Center", "bold"))
    print(c("  PFE 2025", "gray"))
    print(c("═" * 62, "cyan"))
    print()

def section(title):
    print()
    print(c(f"▶  {title}", "bold"))
    print(c("─" * 50, "gray"))

def info(msg):
    print(c(f"   {msg}", "white"))

def success(msg):
    print(c(f"   ✔  {msg}", "green"))

def warn(msg):
    print(c(f"   ⚠  {msg}", "yellow"))

def error(msg):
    print(c(f"   ✘  {msg}", "red"))

def step(msg):
    print(c(f"   →  {msg}", "cyan"))


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — AUDIO INPUT (FILE OR MIC)
# ══════════════════════════════════════════════════════════════════════════════

def ask_input_mode():
    section("Input Selection")
    print(c("   Select audio source:", "white"))
    print(c("   [1]  Existing audio file (.wav / .ulaw / .pcm)", "white"))
    print(c("   [2]  Record from microphone", "white"))
    print()
    while True:
        choice = input(c("   Your choice (1 or 2): ", "cyan")).strip()
        if choice in ("1", "2"):
            return choice
        warn("Please enter 1 or 2.")


def get_file_path():
    while True:
        path = input(c("   Path to audio file: ", "cyan")).strip().strip('"')
        if os.path.isfile(path):
            return path
        error(f"File not found: {path}")


def convert_to_wav(input_path, client_channel=None):
    out_path = os.path.join(TEMP_DIR, "demo_input_converted.wav")

    if client_channel is not None:
        # Extract only the requested channel so the mixed agent voice never
        # reaches the ASR/emotion pipeline.
        # pan=mono|c0=c{N} picks channel N from the source and outputs mono.
        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-af", f"pan=mono|c0=c{client_channel}",
            "-ar", "16000",
            "-sample_fmt", "s16",
            out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            # Source may already be mono — fall back to plain mono mix with a warning
            warn(f"Canal {client_channel} introuvable (fichier mono?) — utilisation du mix stéréo")
            cmd = [
                "ffmpeg", "-y",
                "-i", input_path,
                "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
                out_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg conversion failed:\n{result.stderr}")
        else:
            step(f"Canal client extrait : canal {client_channel} ({'gauche' if client_channel == 0 else 'droit'})")
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", input_path,
            "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
            out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg conversion failed:\n{result.stderr}")

    return out_path


def record_from_mic():
    section("Microphone Recording")
    info("Recording will start immediately.")
    info("Press  ENTER  at any time to stop recording.")
    print()

    frames     = []
    stop_event = threading.Event()

    def callback(indata, frame_count, time_info, status):
        if not stop_event.is_set():
            frames.append(indata.copy())

    stream = sd.InputStream(
        samplerate=MIC_SAMPLERATE,
        channels=1,
        dtype="int16",
        callback=callback
    )

    with stream:
        step("Recording... (press ENTER to stop)")
        input()
        stop_event.set()

    if not frames:
        raise RuntimeError("No audio captured from microphone.")

    audio    = np.concatenate(frames, axis=0).flatten()
    duration = len(audio) / MIC_SAMPLERATE
    success(f"Recorded {duration:.1f} seconds of audio")

    out_path = os.path.join(OUTPUTS_DIR, "demo_recording.wav")
    sf.write(out_path, audio, MIC_SAMPLERATE, subtype="PCM_16")
    success(f"Saved to {out_path}")
    return out_path


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_audio(wav_path, denoise=True):
    from scipy.signal import butter, filtfilt

    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio[:, 0]

    # High-pass filter — remove rumble below 80 Hz (telephony doesn't go that low anyway)
    b, a  = butter(4, 80 / (sr / 2), btype="high")
    audio = filtfilt(b, a, audio).astype(np.float32)

    # Telephone lowpass filter — G.711 µ-law (8kHz source) has real content only up to
    # ~3800 Hz. After resampling to 16kHz the band 4kHz–8kHz is just empty zeros/noise.
    # Whisper hallucinates when it sees this unnatural frequency pattern.
    # Cutting at 3800 Hz explicitly tells Whisper "this is telephone bandwidth" audio.
    if sr > 8000:
        nyq = sr / 2
        cutoff = min(3800, nyq * 0.95)   # never exceed Nyquist
        b_lp, a_lp = butter(4, cutoff / nyq, btype="low")
        audio = filtfilt(b_lp, a_lp, audio).astype(np.float32)

    # Noise reduction — skip when audio is already pre-cleaned (--no-denoise flag)
    if denoise:
        try:
            import noisereduce as nr
            audio = nr.reduce_noise(y=audio, sr=sr, stationary=True, prop_decrease=0.75)
            audio = audio.astype(np.float32)
        except Exception:
            pass  # noisereduce optional — skip if unavailable
    else:
        step("Noise reduction ignorée (audio déjà nettoyé)")

    # RMS normalisation — more stable than peak for speech
    rms = np.sqrt(np.mean(audio ** 2))
    if rms > 0:
        audio = audio / rms * 0.1   # target RMS ≈ 0.1 (comfortable Whisper input level)
    audio = np.clip(audio, -1.0, 1.0).astype(np.float32)

    return audio, sr


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — ASR (Whisper Tunisian Dialect)
# ══════════════════════════════════════════════════════════════════════════════

_fw_model  = None
_fw_loaded = False


def load_whisper():
    """Load faster-whisper large-v3-turbo (INT8, CUDA) once and cache globally.

    Replaces the old transformers-based TuniSpeech loader, which segfaulted on
    transformers 5.x and required ~16 GB VRAM. faster-whisper uses ctranslate2
    (INT8, ~2 GB VRAM) and works on a 4 GB GPU.

    Returns (model, None) — the second slot is kept for call-site compatibility
    with the old (model, processor) signature.
    """
    global _fw_model, _fw_loaded

    if _fw_loaded:
        return _fw_model, None

    try:
        from faster_whisper import WhisperModel

        _fw_model  = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8")
        _fw_loaded = True
        success("faster-whisper large-v3-turbo loaded (GPU INT8)")
        return _fw_model, None

    except Exception as e:
        warn(f"faster-whisper failed to load: {e} — ASR disabled.")
        _fw_loaded = True
        return None, None


def unload_whisper():
    """Release faster-whisper from GPU memory.

    With the whole-file transcription pass, ASR runs once up front and is not
    needed during the per-window emotion loop. Freeing it here lets TuniBERT +
    the large XLM-RoBERTa NLI model fit alongside on small (4 GB) GPUs — without
    this, loading all three at once causes a CUDA OOM during transcription.
    """
    global _fw_model, _fw_loaded
    _fw_model  = None
    _fw_loaded = False
    try:
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _is_hallucination(text):
    """True if a transcript segment looks like a Whisper hallucination.

    Combines the known-boilerplate substring set with structural repetition
    guards (consecutive repeats, stem loops, low unique-word ratio, bigram loops).
    Applied per ASR segment, so the word-count cap is intentionally NOT here —
    natural faster-whisper segments are already sentence-sized.
    """
    if not text:
        return False

    if any(h in text for h in HALLUCINATIONS):
        return True

    # Script sanity: we decode with language="ar", so real speech comes out in
    # Arabic script (French loanwords get transliterated, e.g. الفيبر اوبتيك).
    # On noisy fragments Whisper hallucinates Latin-script junk (often Icelandic
    # or English). A segment whose letters are mostly non-Arabic is not speech.
    letters = [ch for ch in text if ch.isalpha()]
    if len(letters) >= 8:
        arabic = sum(1 for ch in letters if "؀" <= ch <= "ۿ")
        if arabic / len(letters) < 0.5:
            return True

    # Keypad/DTMF beeps and hold tones decode as long digit strings
    # (Arabic-Indic digits are not caught by the letter-ratio check above).
    visible = [ch for ch in text if not ch.isspace()]
    if len(visible) >= 8:
        digits = sum(1 for ch in visible if ch.isdigit())
        if digits / len(visible) > 0.5:
            return True

    # Corrupted decodes mix CJK/Hangul or the U+FFFD replacement char into the
    # text (e.g. "له�창ol", "我們"). When that happens the whole segment decode
    # is unreliable — drop it; the annotator/pipeline rely on audio anyway.
    for ch in text:
        if ch == "�" or "一" <= ch <= "鿿" or "가" <= ch <= "힯" \
                or "぀" <= ch <= "ヿ" or "ᄀ" <= ch <= "ᇿ":
            return True

    words = text.split()
    if len(words) >= 4:
        # Consecutive exact repeat > 4 times
        max_run = cur_run = 1
        for j in range(1, len(words)):
            cur_run = cur_run + 1 if words[j] == words[j - 1] else 1
            max_run = max(max_run, cur_run)
        if max_run > 4:
            return True

        # Stem-variation loops (باهية/باهيتها/باهتها)
        if len(words) > 10:
            stems = [w[:4] for w in words if len(w) >= 4]
            if stems:
                from collections import Counter
                _, top_count = Counter(stems).most_common(1)[0]
                if top_count / len(stems) > 0.65:
                    return True

        # Overall unique-word ratio (long segments only)
        if len(words) > 20 and len(set(words)) / len(words) < 0.25:
            return True

        # Bigram loop — two alternating words repeating endlessly
        if len(words) >= 8:
            bigrams = [f"{words[k]} {words[k+1]}" for k in range(len(words) - 1)]
            from collections import Counter
            _, bg_count = Counter(bigrams).most_common(1)[0]
            if bg_count / len(bigrams) > 0.50:
                return True

    return False


def transcribe_full(audio_float32, fw_model):
    """
    Transcribe the ENTIRE recording in a single pass with word-level timestamps.

    Why whole-file instead of per-window: faster-whisper has its own VAD and is
    built to transcribe continuous audio. Chopping speech into fixed 10s windows
    feeds it sentence *fragments* at the boundaries, which it tends to fill with
    hallucinated boilerplate. One continuous pass gives natural sentence
    boundaries and near-zero hallucination. Each window later pulls the words
    whose timestamps fall inside it (see ``text_for_window``).

    Returns a flat list of (word_start, word_end, word_text), already
    hallucination-filtered at the segment level. Empty list if ASR is disabled.
    """
    if fw_model is None:
        return []

    try:
        segments, _ = fw_model.transcribe(
            audio_float32,
            language="ar",
            initial_prompt=WHISPER_INITIAL_PROMPT,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=300, min_speech_duration_ms=200),
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.0,
            log_prob_threshold=-0.8,
            suppress_blank=True,
        )

        words = []
        for s in segments:
            seg_text = s.text.strip()
            if not seg_text or _is_hallucination(seg_text):
                continue  # drop the whole hallucinated/empty segment
            if getattr(s, "words", None):
                for w in s.words:
                    tok = w.word.strip()
                    if tok:
                        words.append((float(w.start), float(w.end), tok))
            else:
                # Fallback when word timestamps are unavailable: pin to seg start
                words.append((float(s.start), float(s.end), seg_text))
        return words

    except Exception as e:
        warn(f"ASR transcription failed: {e}")
        return []


def text_for_window(words, t_start, t_end):
    """Assemble the transcript for a [t_start, t_end) analysis window.

    A word belongs to the window whose span contains the word's midpoint, so
    each word lands in exactly one window (no duplication across boundaries).
    """
    parts = [tok for (ws, we, tok) in words if t_start <= (ws + we) / 2.0 < t_end]
    return " ".join(parts).strip()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — SENTIMENT (TuniBert + Zero-Shot NLI + post-processing)
# ══════════════════════════════════════════════════════════════════════════════

_tunibert_pipeline = None
_tunibert_loaded   = False

_nli_pipeline = None
_nli_loaded   = False

LABEL_MAP = {"LABEL_0": "Neutral", "LABEL_1": "Positive", "LABEL_2": "Negative"}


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
        success(f"TuniBert loaded ({'GPU' if device == 0 else 'CPU'})")
        return _tunibert_pipeline
    except Exception as e:
        warn(f"TuniBert failed to load: {e} — sentiment disabled.")
        _tunibert_loaded = True
        return None


def unload_emotion_models():
    """Free TuniBERT + NLI from the GPU at the END of a pipeline run.

    Both loaders cache their pipeline in module globals, so in a long-lived process
    (the dashboard backend) they stay resident on the 4 GB GPU forever. The NEXT run's
    faster-whisper then has ~1.5 GB left → long calls transcribe to nothing (the
    'text-less re-analysis reports' artifact). Same philosophy as OLLAMA_KEEP_ALIVE=0:
    a small reload cost per run buys a deterministic ASR."""
    global _tunibert_pipeline, _tunibert_loaded, _nli_pipeline, _nli_loaded
    _tunibert_pipeline = None
    _tunibert_loaded = False
    _nli_pipeline = None
    _nli_loaded = False
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def load_nli():
    """
    Load XLM-RoBERTa-large-XNLI for zero-shot complaint detection.
    Loaded once and cached. Only used when TuniBERT says Positive or Neutral
    on a segment with enough words — so VRAM pressure is minimal.
    """
    global _nli_pipeline, _nli_loaded
    if _nli_loaded:
        return _nli_pipeline
    try:
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        _nli_pipeline = pipeline(
            "zero-shot-classification",
            model=NLI_MODEL_ID,
            device=device,
        )
        _nli_loaded = True
        success(f"NLI complaint detector loaded ({'GPU' if device == 0 else 'CPU'})")
        return _nli_pipeline
    except Exception as e:
        warn(f"NLI model failed to load: {e} — complaint detection disabled.")
        _nli_loaded = True
        return None


def is_complaint_nli(text, nli_pipe):
    """
    Zero-shot NLI check: does this text entail a complaint?

    Returns (is_complaint: bool, entailment_score: float).
    Uses a single Arabic hypothesis for best cross-lingual transfer.
    Only called when TuniBERT is not already confident about Negative,
    so this acts as a safety net for TuniBERT domain-mismatch errors.

    Guard: question-starting segments are neutral inquiries, not complaints.
    NLI over-triggers on them because interrogative phrases like
    "قداش لازمني نخلص" superficially resemble complaint language.
    """
    if nli_pipe is None or not text:
        return False, 0.0

    words = [w for w in text.strip().split() if w]
    if len(words) < NLI_MIN_WORDS:
        return False, 0.0

    # Guard 1: question words → neutral inquiry, never a complaint
    _NLI_QUESTION_GUARD = {
        "قداش", "كيفاش", "وقتاش", "شنوا", "شكون", "علاش", "فين",
        "كيف", "متى", "ماذا", "أين", "لماذا", "نحب نعرف", "شبيه",
    }
    if any(q in text for q in _NLI_QUESTION_GUARD):
        return False, 0.0

    # Guard 2: satisfaction/resolution words → positive outcome, never a complaint
    # Whisper spelling is inconsistent so we cover variants (مرسي/مارسي, باهي/بياهي etc.)
    _NLI_SATISFACTION_GUARD = {
        "مرسي", "مارسي", "merci", "بوكو", "parfait", "سوبير",
        "تحل", "تحلت", "تحلو", "مزيان", "برشا", "شكرا", "يعيشك",
        "باهي", "باهية", "بياهي", "بياهية", "باهيه",
    }
    if any(w in text for w in _NLI_SATISFACTION_GUARD):
        return False, 0.0

    try:
        result = nli_pipe(
            text[:512],
            candidate_labels=["شكوى", "رضا"],   # complaint vs satisfaction
            hypothesis_template="{}",
        )
        # result["labels"][0] is the top label, result["scores"][0] its score
        label_scores = dict(zip(result["labels"], result["scores"]))
        complaint_score = label_scores.get("شكوى", 0.0)
        return complaint_score > NLI_ENTAIL_THRESHOLD, round(complaint_score, 3)
    except Exception:
        return False, 0.0


# ── Vocabulary lists ───────────────────────────────────────────────────────────

QUESTION_WORDS = [
    "كيفاش", "قداش", "وقتاش", "شنوا", "شكون", "علاش", "فين", "كيف",
    "متى", "ماذا", "من", "أين", "لماذا", "كيف", "نحب نسأل", "عندي سؤال"
]

NEGATED_POSITIVES = [
    "ما عادش", "تحل", "صلح", "ولى", "راني نحب", "بغيت"
]

POSITIVE_INDICATORS = [
    "شكرا", "برشا", "مزيان", "واخا", "عيشك", "يعيشك", "بركاللا",
    # باهي variants — Whisper often misspells this
    "باهي", "باهية", "بياهي", "بياهية", "باهيه",
    # French code-switching — multiple spellings because Whisper is inconsistent
    "مرسي", "مارسي", "مارسيي", "merci", "merci beaucoup", "بوكو", "سوبير", "parfait",
    # Resolution words — in call center context these signal satisfaction
    "تحل", "تحلت", "تحلو", "تحلت المشكلة", "مشكلتي تحلت",
]

BACKCHANNEL_WORDS = {
    "اي", "ايه", "اوه", "اوكي", "اوك", "واخا", "نعم", "آه", "اه",
    "باهي", "داكور", "هيا", "هاه", "ها", "لا", "او", "يو", "اوي",
    "هه", "اهه", "يعني", "معناها", "هاكا", "هكا", "هكى",
}

CLOSING_WORDS = {
    "باهي", "باهية", "باسلامة", "داكور", "اوكي", "سلامة", "وداعا",
    "مع السلامة", "شكرا", "يعيشك", "بسلامة", "تو", "عاود", "تكلمني",
    "اوكي", "اي داتور",
}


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

    # Strong satisfaction override: even high-confidence Negative gets corrected
    # when multiple satisfaction signals are present (e.g. "باهي مارسي بوكو").
    # TuniBERT systematically misfires on these in call-center context.
    STRONG_POSITIVE = {"باهي", "بياهي", "باهية", "مزيان", "مرسي", "مارسي", "شكرا", "يعيشك", "بركاللا"}
    hits = sum(1 for w in STRONG_POSITIVE if w in text_lower)
    if hits >= 2:
        return "Positive", "rule_strong_satisfaction"

    return raw_label, "model"


def classify_text(text, pipe, nli_pipe=None):
    """
    Classify sentiment of a transcript segment.

    Pipeline:
      1. Guard 1 — pure backchannel → Neutral (skip model)
      2. TuniBERT classification
      3. Guard 2 — short + low-conf Negative → demote to Neutral
      4. Post-processing rules (question words, negated positives)
      5. NLI complaint check — if TuniBERT says Positive or Neutral
         AND the NLI model detects a complaint → override to Negative
         This replaces the brittle COMPLAINT_PHRASES lexicon.
    """
    if pipe is None or not text or len(text.strip()) < 3:
        return None, None, None, None, 0.0, {}

    words      = [w for w in text.strip().split() if w]
    meaningful = [w for w in words if w not in BACKCHANNEL_WORDS]

    # Guard 1: pure backchannel → Neutral
    if len(meaningful) <= 2:
        return "Neutral", 1.0, "Neutral", "rule_short_backchannel", 0.0, {}

    try:
        results    = pipe(text[:512])[0]
        scores     = {r["label"]: r["score"] for r in results}
        top        = max(results, key=lambda x: x["score"])
        raw_label  = LABEL_MAP.get(top["label"], top["label"])
        confidence = top["score"]

        # Full class distribution, keyed by human-readable label. The learned
        # fusion consumes this — the runner-up probability is the strongest
        # signal on borderline Neutral/Negative segments.
        probs = {LABEL_MAP.get(k, k): round(v, 4) for k, v in scores.items()}

        # Guard 2: short + Negative + low confidence → demote
        if raw_label == "Negative" and len(meaningful) < 3 and confidence < 0.95:
            neutral_score = scores.get("LABEL_0", 0.5)
            return "Neutral", neutral_score, "Neutral", "rule_short_negative_demote", 0.0, probs

        # Post-processing rules
        final_label, rule = apply_post_processing(text, raw_label, scores, confidence)

        # ── NLI complaint check ───────────────────────────────────────────
        # Only run when TuniBERT did NOT already confidently predict Negative.
        # This is the generalised replacement for the COMPLAINT_PHRASES lexicon:
        # instead of matching fixed strings, we ask the NLI model whether the
        # text semantically entails a complaint — works for any phrasing.
        nli_score = 0.0
        if final_label in ("Positive", "Neutral") and nli_pipe is not None:
            complaint_detected, nli_score = is_complaint_nli(text, nli_pipe)
            if complaint_detected:
                return "Negative", confidence, raw_label, "rule_nli_complaint", nli_score, probs

        return final_label, confidence, raw_label, rule, nli_score, probs

    except Exception:
        return None, None, None, None, 0.0, {}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — PROSODY EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_prosody(audio_float32, sr):
    try:
        import librosa

        pitches, magnitudes = librosa.piptrack(y=audio_float32, sr=sr, fmin=75, fmax=400)
        pitch_vals = []
        for t in range(pitches.shape[1]):
            idx = magnitudes[:, t].argmax()
            p   = pitches[idx, t]
            if p > 75:
                pitch_vals.append(p)

        pitch_mean   = float(np.mean(pitch_vals))  if pitch_vals else 0.0
        pitch_std    = float(np.std(pitch_vals))   if pitch_vals else 0.0
        pitch_range  = float(np.ptp(pitch_vals))   if pitch_vals else 0.0
        voiced_ratio = len(pitch_vals) / max(pitches.shape[1], 1)

        rms         = librosa.feature.rms(y=audio_float32)[0]
        energy_mean = float(np.mean(rms))
        energy_std  = float(np.std(rms))
        energy_db   = float(librosa.amplitude_to_db(np.array([energy_mean]))[0])

        hop_length = 512
        onset_env  = librosa.onset.onset_strength(
            y=audio_float32, sr=sr, hop_length=hop_length
        )
        onset_rate = float(np.mean(onset_env))

        if len(pitch_vals) > 1:
            diffs  = np.abs(np.diff(pitch_vals))
            jitter = float(np.mean(diffs) / max(pitch_mean, 1)) * 100
        else:
            jitter = 0.0

        if len(rms) > 1:
            shimmer = float(np.std(rms) / max(np.mean(rms), 1e-6)) * 100
        else:
            shimmer = 0.0

        pitch_score  = float(np.clip((pitch_std  - 30.0) / 100.0, 0.0, 1.0))
        energy_score = float(np.clip((energy_db  + 45.0) /  30.0, 0.0, 1.0))
        rate_score   = float(np.clip((onset_rate -  0.5) /   2.5, 0.0, 1.0))
        jitter_score = float(np.clip( jitter             /   8.0, 0.0, 1.0))

        stress = (
            0.25 * pitch_score   +
            0.35 * energy_score  +
            0.25 * rate_score    +
            0.15 * jitter_score
        )
        stress = float(np.clip(stress, 0.0, 1.0))

        if stress < 0.25:
            hint = "Calm/Neutral"
        elif stress < 0.45:
            hint = "Neutral"
        elif stress < 0.65:
            hint = "Frustrated"
        elif stress < 0.80:
            hint = "Angry/Stressed"
        else:
            hint = "Sad/Distressed"

        return {
            "pitch_mean":         round(pitch_mean,   2),
            "pitch_std":          round(pitch_std,    2),
            "pitch_range":        round(pitch_range,  2),
            "voiced_ratio":       round(voiced_ratio, 3),
            "energy_mean":        round(energy_mean,  5),
            "energy_std":         round(energy_std,   5),
            "energy_db_mean":     round(energy_db,    2),
            "speaking_rate":      round(onset_rate,   4),
            "jitter":             round(jitter,       4),
            "shimmer":            round(shimmer,      4),
            "tonal_stress_score": round(stress,       3),
            "prosody_hint":       hint,
        }

    except Exception as e:
        return {
            "tonal_stress_score": 0.0,
            "prosody_hint":       "Unknown",
            "error":              str(e),
        }


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — FUSION
# ══════════════════════════════════════════════════════════════════════════════

def fuse(text_emotion, prosody_hint, stress_score, confidence, transcript=""):
    STRESSED = {"Frustrated", "Angry/Stressed", "Sad/Distressed"}
    CALM     = {"Calm/Neutral", "Neutral"}

    words_in_transcript = set((transcript or "").split())
    closing_hit_count   = sum(1 for w in words_in_transcript if w in CLOSING_WORDS)
    is_closing          = closing_hit_count >= 2

    if stress_score < 0.30:
        intensity = "low"
    elif stress_score < 0.60:
        intensity = "medium"
    else:
        intensity = "high"

    if text_emotion == "Negative" and prosody_hint in STRESSED:
        return "Negative", intensity, "rule1_both_negative"

    if (text_emotion == "Neutral"
            and prosody_hint in STRESSED
            and stress_score > 0.70
            and (confidence is None or confidence < 0.75)
            and not is_closing):
        return "Negative", "medium", "rule2_prosody_upgrade"

    if text_emotion == "Negative" and prosody_hint in CALM:
        if confidence is not None and confidence < 0.75:
            return "Neutral", "low", "rule3_lowconf_negative_demote"
        return "Negative", "low", "rule3_calm_voice"

    if text_emotion == "Positive" and prosody_hint in CALM:
        return "Positive", intensity, "rule4_both_positive"

    if (text_emotion == "Positive"
            and prosody_hint in STRESSED
            and stress_score > 0.75):
        if is_closing:
            return "Positive", intensity, "rule5_closing_positive"
        return "Negative", "medium", "rule5_sarcasm_flip"

    if confidence is not None and confidence < 0.60 and prosody_hint in STRESSED:
        return "Negative", "medium", "rule6_prosody_override"

    if text_emotion == "Neutral" and prosody_hint in CALM:
        return "Neutral", "low", "rule7_both_neutral"

    return text_emotion, intensity, "default"


# ── Learned fusion (RandomForest trained on labeled segments) ──────────────────
# Replaces the hand-coded rules above when models/fusion_rf.joblib exists.
# Trained by scripts/train_fusion.py; features come from fusion_features.py so the
# model sees identical inputs at train and inference time.
_fusion_bundle = None
_fusion_loaded = False


def load_fusion_model():
    """Load the learned fusion model if present; None → fall back to rule-based fuse()."""
    global _fusion_bundle, _fusion_loaded
    if _fusion_loaded:
        return _fusion_bundle
    _fusion_loaded = True
    path = os.path.join(PROJECT_ROOT, "models", "fusion_rf.joblib")
    if not os.path.exists(path):
        return None
    try:
        import joblib
        _fusion_bundle = joblib.load(path)
        return _fusion_bundle
    except Exception as e:
        warn(f"Could not load fusion model ({e}) — using rule-based fusion.")
        _fusion_bundle = None
        return None


def fuse_learned(bundle, text_emotion, confidence, nli_score, stress, prosody,
                 probs=None, egemaps=None):
    """Predict final emotion with the learned model. Intensity stays prosody-derived."""
    from fusion_features import build_features
    feats = build_features(text_emotion or "N/A", confidence, nli_score, stress, prosody,
                           probs=probs, egemaps=egemaps)
    # Older models expect fewer features (e.g. 12 before eGeMAPS) — slice to fit.
    n_expected = getattr(bundle["model"], "n_features_in_", len(feats))
    pred  = bundle["model"].predict([feats[:n_expected]])[0]
    intensity = "low" if stress < 0.30 else "medium" if stress < 0.60 else "high"
    return pred, intensity, "learned_rf"


# ── eGeMAPS acoustic features (openSMILE) — the strongest signal ──────────────
_smile = None


def _get_smile():
    global _smile
    if _smile is None:
        import opensmile
        _smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                                 feature_level=opensmile.FeatureLevel.Functionals)
    return _smile


def extract_egemaps(chunk, sr):
    """88 eGeMAPSv02 functionals for a window. Extracted from RAW (un-preprocessed)
    audio to match training. Returns [] on too-short/failed windows → zeros downstream."""
    try:
        if chunk is None or len(chunk) < sr:   # need >= 1s of audio
            return []
        smile = _get_smile()
        v = smile.process_signal(np.asarray(chunk, dtype="float32"), sr).to_numpy()[0]
        return [float(x) for x in np.nan_to_num(v)]
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def analyze_audio(wav_path, denoise=True, client_channel=None):
    # ── Stage 1: ASR with the GPU to itself ─────────────────────────────────────
    # The emotion models (TuniBERT + large XLM-RoBERTa NLI) together reserve
    # ~2.7 GB. Loading them alongside faster-whisper OOMs a 4 GB GPU during
    # transcription. Since ASR is now a single up-front pass, we load only Whisper,
    # transcribe the whole file, free it, THEN load the emotion models.
    section("Loading ASR")
    whisper_model, _ = load_whisper()

    section("Preprocessing Audio")
    audio_float, sr = preprocess_audio(wav_path, denoise=denoise)
    total_sec     = len(audio_float) / sr
    total_windows = int(np.ceil(len(audio_float) / WINDOW_SAMPLES))
    step(f"Duration: {total_sec:.1f}s  |  Windows: {total_windows}  ({WINDOW_SEC}s each)")

    # Raw (un-preprocessed) channel audio for eGeMAPS — must match how the model
    # was trained (acoustic features are sensitive to denoise/normalisation).
    try:
        raw_audio, raw_sr = sf.read(wav_path, dtype="float32")
        if raw_audio.ndim > 1:
            raw_audio = raw_audio[:, 0]
    except Exception:
        raw_audio, raw_sr = audio_float, sr

    # ── Transcribe the WHOLE recording once (word-level timestamps) ──────────────
    # ASR needs continuous audio, not 10s fragments. Each window below pulls the
    # words that fall inside it. This eliminates boundary-fragment hallucinations.
    section("Transcribing (full pass)")
    asr_words = transcribe_full(audio_float, whisper_model)
    step(f"{len(asr_words)} words recognised across the recording")

    # Free ASR from the GPU before loading the emotion models.
    unload_whisper()

    # ── Stage 2: load emotion models now that the GPU is free ────────────────────
    section("Loading Emotion Models")
    tunibert = load_tunibert()
    nli      = load_nli()
    fusion_model = load_fusion_model()
    if fusion_model is not None:
        success(f"Learned fusion active (RF, {fusion_model.get('n_samples','?')} segs, "
                f"honest kappa {fusion_model.get('cv_kappa_loco','?')})")
    else:
        info("Learned fusion model not found — using rule-based fusion.")

    section("Analyzing Segments")
    print()

    results = []

    for i in range(total_windows):
        start   = i * WINDOW_SAMPLES
        end     = min(start + WINDOW_SAMPLES, len(audio_float))
        chunk   = audio_float[start:end]
        t_start = i * WINDOW_SEC
        t_end   = t_start + (end - start) / sr

        rms_val = float(np.sqrt(np.mean(chunk ** 2)))
        if rms_val < 0.005:
            seg = {
                "segment":     i + 1,
                "time_start":  round(t_start, 1),
                "time_end":    round(t_end,   1),
                "skipped":     True,
                "skip_reason": "silence",
            }
            results.append(seg)
            _print_segment_row(i + 1, t_start, t_end, skip=True, reason="silence")
            continue

        transcript = text_for_window(asr_words, t_start, t_end)

        text_emotion, confidence, raw_label, rule, nli_score, tb_probs = classify_text(
            transcript, tunibert, nli_pipe=nli
        )

        prosody = extract_prosody(chunk, sr)
        stress  = prosody.get("tonal_stress_score", 0.0)
        hint    = prosody.get("prosody_hint", "Unknown")

        # eGeMAPS from the RAW window (the dominant signal in the learned fusion)
        ege_chunk = raw_audio[int(t_start * raw_sr): int(t_end * raw_sr)]
        egemaps   = extract_egemaps(ege_chunk, raw_sr)

        if fusion_model is not None:
            # Learned fusion uses TuniBERT + NLI + prosody + eGeMAPS features directly,
            # so it also handles no-transcript segments (TuniBERT one-hot = zeros).
            final_emotion, intensity, fusion_rule = fuse_learned(
                fusion_model, text_emotion, confidence, nli_score, stress, prosody,
                probs=tb_probs, egemaps=egemaps,
            )
        elif text_emotion:
            final_emotion, intensity, fusion_rule = fuse(
                text_emotion, hint, stress, confidence,
                transcript=transcript or ""
            )
        else:
            if hint in {"Frustrated", "Angry/Stressed", "Sad/Distressed"}:
                final_emotion, intensity, fusion_rule = "Negative", "medium", "prosody_only"
            elif hint == "Calm/Neutral":
                final_emotion, intensity, fusion_rule = "Positive",  "low",    "prosody_only"
            else:
                final_emotion, intensity, fusion_rule = "Neutral",   "low",    "prosody_only"

        seg = {
            "segment":       i + 1,
            "time_start":    round(t_start, 1),
            "time_end":      round(t_end,   1),
            "skipped":       False,
            "transcript":    transcript or "",
            "text_emotion":  text_emotion  or "N/A",
            "confidence":    round(confidence, 3) if confidence else None,
            "raw_label":     raw_label     or "N/A",
            "pp_rule":       rule          or "N/A",
            "nli_score":     nli_score,
            "tb_probs":      tb_probs,
            "egemaps":       egemaps,
            "prosody":       prosody,
            "prosody_hint":  hint,
            "stress_score":  stress,
            "final_emotion": final_emotion,
            "intensity":     intensity,
            "fusion_rule":   fusion_rule,
        }
        results.append(seg)
        _print_segment_row(
            i + 1, t_start, t_end,
            transcript=transcript,
            text_emotion=text_emotion,
            prosody_hint=hint,
            final_emotion=final_emotion,
            intensity=intensity,
            stress=stress,
            fusion_rule=fusion_rule,
            confidence=confidence,
            nli_score=nli_score,
            pp_rule=rule,
        )

    return results


def _print_segment_row(idx, t_start, t_end,
                        skip=False, reason="",
                        transcript=None, text_emotion=None,
                        prosody_hint=None,
                        final_emotion=None, intensity=None,
                        stress=None, fusion_rule=None,
                        confidence=None, nli_score=0.0,
                        pp_rule=None):
    SEP      = c("  |  ", "gray")
    seg_str  = c(f"Seg {idx:03d}", "bold")
    time_str = c(f"[{t_start:6.1f}s - {t_end:6.1f}s]", "gray")

    if skip:
        print(f"\n  {seg_str}  {time_str}  {c('(silent - skipped)', 'gray')}")
        return

    print(f"\n  {seg_str}  {time_str}")
    print(f"  {c('-' * 58, 'gray')}")

    tx = (transcript or "").strip()
    if tx:
        words, line, lines = tx.split(), "", []
        for w in words:
            if len(line) + len(w) + 1 > 75:
                lines.append(line.strip())
                line = w + " "
            else:
                line += w + " "
        if line.strip():
            lines.append(line.strip())
        print(f"  {c('ASR    >', 'cyan')}  {c(lines[0], 'magenta')}")
        for extra_line in lines[1:]:
            print(f"            {c(extra_line, 'magenta')}")
    else:
        print(f"  {c('ASR    >', 'cyan')}  {c('(no transcript)', 'gray')}")

    if text_emotion and text_emotion != "N/A":
        te_col       = EMOTION_COLORS.get(text_emotion, "white")
        conf_str     = f" ({confidence:.0%})" if confidence else ""
        tunibert_str = c(f"TuniBert: {text_emotion}{conf_str}", te_col)
    else:
        tunibert_str = c("TuniBert: --", "gray")

    ph     = prosody_hint or "Unknown"
    ph_col = ("red"     if ph in {"Angry/Stressed", "Frustrated"}
              else "magenta" if ph == "Sad/Distressed"
              else "green"   if ph == "Calm/Neutral"
              else "cyan")
    prosody_str = c(f"Prosody: {ph}", ph_col)

    sv     = stress or 0.0
    filled = int(sv * 10)
    bar    = c("#" * filled, "red") + c("." * (10 - filled), "gray")
    stress_str = f"Stress: [{bar}] {sv:.2f}"

    print(f"  {tunibert_str}{SEP}{prosody_str}{SEP}{stress_str}")

    # Show NLI complaint score when it was the deciding factor
    if pp_rule == "rule_nli_complaint" and nli_score > 0:
        print(f"  {c(f'🔍 NLI complaint score: {nli_score:.2f} → overriding to Negative', 'yellow')}")

    ecol   = EMOTION_COLORS.get(final_emotion, "white")
    icon   = EMOTION_ICONS.get(final_emotion, "?")
    intens = c(f"[{intensity}]", "yellow") if intensity else ""
    rule   = c(f"via {fusion_rule}", "gray") if fusion_rule else ""
    fused  = c(f"{icon}  RESULT: {final_emotion}", ecol)
    print(f"  {c('==', 'gray')} {fused}  {intens}  {rule}")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — SUMMARY + REPORT
# ══════════════════════════════════════════════════════════════════════════════

def compute_summary(results):
    active = [r for r in results if not r.get("skipped")]
    total  = len(results)
    skip   = total - len(active)

    counts   = {"Positive": 0, "Neutral": 0, "Negative": 0}
    stresses = []
    for r in active:
        em = r.get("final_emotion", "Neutral")
        if em in counts:
            counts[em] += 1
        stresses.append(r.get("stress_score", 0.0))

    dominant = max(counts, key=counts.get) if active else "Unknown"

    if stresses:
        n     = len(stresses)
        third = max(n // 3, 1)
        s1 = stresses[:third]
        s2 = stresses[third:2*third] if n > 1 else stresses
        s3 = stresses[2*third:]      if n > 2 else stresses[-1:]
        arc = {
            "start":  round(float(np.mean(s1)), 3),
            "middle": round(float(np.mean(s2)), 3),
            "end":    round(float(np.mean(s3)), 3),
        }
    else:
        arc = {"start": 0.0, "middle": 0.0, "end": 0.0}

    escalation = arc["end"] > arc["start"] + 0.15

    return {
        "total_segments":    total,
        "active_segments":   len(active),
        "skipped_segments":  skip,
        "emotion_counts":    counts,
        "dominant_emotion":  dominant,
        "avg_stress":        round(float(np.mean(stresses)), 3) if stresses else 0.0,
        "stress_arc":        arc,
        "stress_escalation": escalation,
    }


def print_summary(summary, source_path):
    section("Call Summary")

    dominant = summary["dominant_emotion"]
    dcol     = EMOTION_COLORS.get(dominant, "white")
    dicon    = EMOTION_ICONS.get(dominant, "❓")

    print(f"   {c('Source:', 'gray')}           {source_path}")
    print(f"   {c('Total segments:', 'gray')}   {summary['total_segments']}  "
          f"({c(str(summary['skipped_segments']) + ' skipped', 'gray')})")
    print()
    print(f"   {c('Emotion breakdown:', 'gray')}")
    for emotion, cnt in summary["emotion_counts"].items():
        ecol  = EMOTION_COLORS.get(emotion, "white")
        eicon = EMOTION_ICONS.get(emotion, "")
        pct   = cnt / max(summary["active_segments"], 1) * 100
        bar   = c("■" * int(pct / 5), ecol)
        print(f"     {c(eicon + ' ' + emotion, ecol):<22} {bar}  {cnt} seg  ({pct:.0f}%)")

    print()
    arc = summary["stress_arc"]
    print(f"   {c('Stress arc:', 'gray')}       "
          f"start={arc['start']:.2f}  →  mid={arc['middle']:.2f}  →  end={arc['end']:.2f}")
    if summary["stress_escalation"]:
        print(f"   {c('⚠  Stress escalated significantly over the call!', 'yellow')}")

    print()
    print(f"   {c('Dominant emotion:', 'gray')}  {c(dicon + ' ' + dominant, dcol)}")
    print(f"   {c('Average stress:',  'gray')}  {summary['avg_stress']:.3f}")


def save_report(results, summary, source_path):
    ts       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(OUTPUTS_DIR, f"demo_report_{ts}.json")

    full_transcript = " ".join(
        r.get("transcript", "")
        for r in results
        if not r.get("skipped") and r.get("transcript", "").strip()
    ).strip()

    clean_segments = []
    for r in results:
        if r.get("skipped"):
            clean_segments.append({
                "segment":     r["segment"],
                "time_start":  r["time_start"],
                "time_end":    r["time_end"],
                "skipped":     True,
                "skip_reason": r.get("skip_reason", "silence"),
            })
        else:
            clean_segments.append({
                "segment":             r["segment"],
                "time_start":          r["time_start"],
                "time_end":            r["time_end"],
                "skipped":             False,
                "asr_transcript":      r.get("transcript",    ""),
                "tunibert_raw_label":  r.get("raw_label",     "N/A"),
                "tunibert_label":      r.get("text_emotion",  "N/A"),
                "tunibert_confidence": r.get("confidence"),
                "tunibert_probs":      r.get("tb_probs",      {}),
                "egemaps":             r.get("egemaps",       []),
                "postprocessing_rule": r.get("pp_rule",       "N/A"),
                "nli_complaint_score": r.get("nli_score",     0.0),
                "prosody_hint":        r.get("prosody_hint",  "Unknown"),
                "stress_score":        r.get("stress_score",  0.0),
                "prosody_features":    r.get("prosody",       {}),
                "fusion_rule":         r.get("fusion_rule",   "N/A"),
                "final_emotion":       r.get("final_emotion", "Neutral"),
                "intensity":           r.get("intensity",     "low"),
            })

    report = {
        "generated_at":    datetime.datetime.now().isoformat(),
        "source_file":     source_path,
        "asr_model":       WHISPER_MODEL_ID,
        "nli_model":       NLI_MODEL_ID,
        "full_transcript": full_transcript,
        "summary":         summary,
        "segments":        clean_segments,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    return out_path


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 10 — ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--file", type=str, default=None)
    parser.add_argument("--no-denoise", action="store_true", default=False,
                        help="Skip noise reduction (use when audio is already pre-cleaned)")
    parser.add_argument("--client-channel", type=int, default=0,
                        help="Stereo channel index of the caller (0=left/caller, 1=right/agent). "
                             "Default 0 (caller). Pass -1 for mono files or pre-mixed audio.")
    args, _ = parser.parse_known_args()

    denoise        = not args.no_denoise
    # Negative channel = explicit "mono / already-mixed" → don't extract a channel
    client_channel = args.client_channel if args.client_channel is not None and args.client_channel >= 0 else None

    if args.file:
        raw_path = args.file
        wav_path = convert_to_wav(raw_path, client_channel=client_channel)
        source_label = raw_path
        t0 = time.time()
        results = analyze_audio(wav_path, denoise=denoise)
        elapsed = time.time() - t0
        summary = compute_summary(results)
        report_path = save_report(results, summary, source_label)
        print(f"Report saved: {report_path}")
        print(f"Total processing time: {elapsed:.1f}s")
        try:
            shutil.rmtree(TEMP_DIR)
        except Exception:
            pass
        return

    banner()

    mode = ask_input_mode()

    if mode == "1":
        section("File Input")
        raw_path = get_file_path()
        ext      = os.path.splitext(raw_path)[1].lower()

        if ext in (".ulaw", ".pcm", ".alaw"):
            step(f"Converting {ext} → WAV via ffmpeg...")
        else:
            step("Standardizing WAV to 16kHz mono...")
        wav_path = convert_to_wav(raw_path, client_channel=client_channel)
        source_label = raw_path

    else:
        wav_path     = record_from_mic()
        source_label = wav_path

    t0      = time.time()
    results = analyze_audio(wav_path, denoise=denoise)
    elapsed = time.time() - t0

    summary     = compute_summary(results)
    print_summary(summary, source_label)

    section("Saving Report")
    report_path = save_report(results, summary, source_label)
    success(f"JSON report saved to:  {report_path}")

    section("LLM Analysis (Optional)")
    reply = input(c("   Lancer l'analyse LLM? (o/n): ", "cyan")).strip().lower()

    if reply in {"o", "oui", "y", "yes"}:
        llm_script = os.path.join(SCRIPT_DIR, "llm_agent.py")
        if not os.path.exists(llm_script):
            warn("llm_agent.py introuvable. Analyse LLM ignorée.")
        else:
            step("Lancement de l'analyse LLM (cela peut prendre quelques minutes)...")
            try:
                result = subprocess.run(
                    [sys.executable, llm_script, report_path],
                    cwd=PROJECT_ROOT,
                    timeout=900,
                )
                if result.returncode == 0:
                    success("Analyse LLM terminée.")
                else:
                    warn("Analyse LLM terminée avec erreur. Vérifiez Ollama et le modèle qwen2.5:3b.")
            except subprocess.TimeoutExpired:
                error("Timeout LLM dépassé (15 min). Vérifiez Ollama puis réessayez.")
            except KeyboardInterrupt:
                warn("Analyse LLM interrompue par l'utilisateur.")
            except Exception as e:
                warn(f"Impossible d'exécuter llm_agent.py: {e}")
    else:
        info("Analyse LLM ignorée.")

    print()
    print(c(f"   ⏱  Total processing time: {elapsed:.1f}s", "gray"))
    print(c("═" * 62, "cyan"))
    print()

    try:
        shutil.rmtree(TEMP_DIR)
    except Exception:
        pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
        warn("Interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print()
        error(f"Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
