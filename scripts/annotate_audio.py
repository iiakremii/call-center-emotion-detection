"""
annotate_audio.py
Audio-based annotation tool for Tunisian call-center emotion labels.

For an unlabeled call it:
  1. Extracts the caller channel (default 0) and transcribes the WHOLE file with
     the fixed faster-whisper ASR (so you get text to read alongside the audio).
  2. For each 10-second window, PLAYS the audio clip and shows the transcript,
     then you assign an emotion label by listening (text alone is unreliable —
     the ground truth must be ear-based).
  3. Appends rows to data/ground_truth/annotations.csv in the existing format,
     with resume support (already-labeled windows of this call are skipped).

Controls per segment:
  1 = Negative   2 = Positive   3 = Neutral
  s = Skip (agent turn / unclear / noise)
  r = Replay audio
  u = Undo last label
  q = Save and quit

Usage:
  python scripts/annotate_audio.py --call data/raw_calls/recording-1-0000058-000000000017.pcm.wav
  python scripts/annotate_audio.py --call <file> --channel 0
"""
import os, sys, csv, math, argparse, subprocess, tempfile
import numpy as np
import soundfile as sf
import sounddevice as sd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT       = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import demo  # reuse ASR + preprocessing (no side effects beyond UTF-8 stdout wrap)

ANN_CSV   = os.path.join(ROOT, "data", "ground_truth", "annotations.csv")
FIELDS    = ["text", "label", "call", "start", "end", "auto_label", "corrected"]
WINDOW    = 10
SR        = 16000
SILENCE   = 0.005   # max-amplitude below this = skip without prompting

LABEL_MAP = {"1": "Negative", "2": "Positive", "3": "Neutral"}

# Batch progress: call keys that are fully labeled (all non-silent windows done).
PROGRESS_TXT = os.path.join(ROOT, "data", "ground_truth", "completed_calls.txt")

# Blind second-annotation pass (inter-annotator agreement): labels recorded here,
# NEVER into annotations.csv, and the existing label is hidden during the pass.
SECOND_CSV    = os.path.join(ROOT, "data", "ground_truth", "annotations_second.csv")
SECOND_FIELDS = ["call", "start", "label"]

# Fine-grained sub-emotion for Negative segments — ground truth for the XAI layer.
# Kept in a SEPARATE file (joined by call+start) so annotations.csv keeps its schema.
FINE_CSV    = os.path.join(ROOT, "data", "ground_truth", "fine_labels.csv")
FINE_FIELDS = ["call", "start", "fine_label"]
# 'r' is reserved for replay throughout the tool, so resignation = 'g'
FINE_MAP    = {"a": "anger", "f": "frustration", "g": "resignation", "x": "anxiety"}


# ── helpers ───────────────────────────────────────────────────────────────────
def call_key_from_path(path):
    """annotations.csv stores the call name without the trailing .wav and without
    any _caller/_agent split suffix, so split files and raw files map to the same
    call key (e.g. '...ulaw_caller.wav' → '...ulaw')."""
    base = os.path.basename(path)
    if base.lower().endswith(".wav"):
        base = base[:-4]
    for suf in ("_caller", "_agent"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    return base


def convert_channel(path, channel):
    """Extract one channel → 16kHz mono WAV for natural-volume playback."""
    tmp = os.path.join(tempfile.gettempdir(), "annotate_playback.wav")
    cmd = ["ffmpeg", "-y", "-i", path,
           "-af", f"pan=mono|c0=c{channel}", "-ar", str(SR), "-sample_fmt", "s16", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:  # fall back to plain mono mix (mono sources)
        cmd = ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", str(SR),
               "-sample_fmt", "s16", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"ffmpeg failed:\n{r.stderr[-400:]}")
    return tmp


def load_existing(call_key):
    """Return set of int(start) already labeled for this call (resume support)."""
    done = set()
    if not os.path.exists(ANN_CSV):
        return done
    with open(ANN_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if (row.get("call") or "").strip() == call_key:
                try:
                    done.add(int(float(row["start"])))
                except (ValueError, KeyError, TypeError):
                    pass
    return done


def append_row(text, label, call_key, t_start, t_end):
    write_header = not os.path.exists(ANN_CSV) or os.path.getsize(ANN_CSV) == 0
    with open(ANN_CSV, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({
            "text": text, "label": label, "call": call_key,
            "start": int(t_start), "end": round(float(t_end), 1),
            "auto_label": "", "corrected": "",
        })


def load_completed():
    if not os.path.exists(PROGRESS_TXT):
        return set()
    with open(PROGRESS_TXT, encoding="utf-8") as f:
        return {ln.strip() for ln in f if ln.strip()}


def mark_complete(call_key):
    done = load_completed()
    if call_key not in done:
        with open(PROGRESS_TXT, "a", encoding="utf-8") as f:
            f.write(call_key + "\n")


def print_batch_progress(current_call_key):
    """How many calls in data/processed_calls are done vs remaining."""
    import glob as _glob
    files = [p for p in _glob.glob(os.path.join(ROOT, "data", "processed_calls",
                                                "recording-1-*_caller.wav"))
             if "(" not in os.path.basename(p)]      # skip the (1) duplicate
    all_keys  = {call_key_from_path(p) for p in files}
    completed = load_completed() & all_keys
    remaining = len(all_keys) - len(completed)
    tag = " (this one)" if current_call_key not in completed else ""
    print(f"Batch: {len(completed)}/{len(all_keys)} calls complete — "
          f"{remaining} remaining{tag}")


def append_fine_row(call_key, t_start, fine_label):
    write_header = not os.path.exists(FINE_CSV) or os.path.getsize(FINE_CSV) == 0
    with open(FINE_CSV, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FINE_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({"call": call_key, "start": int(t_start), "fine_label": fine_label})


def remove_fine_rows(call_key, t_start=None):
    """Drop fine labels for a call (all of them, or just one start time)."""
    if not os.path.exists(FINE_CSV):
        return
    with open(FINE_CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows
            if not ((r.get("call") or "").strip() == call_key
                    and (t_start is None or int(float(r.get("start") or -1)) == int(t_start)))]
    with open(FINE_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FINE_FIELDS)
        w.writeheader()
        for r in kept:
            w.writerow({k: r.get(k, "") for k in FINE_FIELDS})


def remove_all_for_call(call_key):
    """Delete every existing label for this call (used by --relabel). Returns count."""
    if not os.path.exists(ANN_CSV):
        return 0
    with open(ANN_CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows if (r.get("call") or "").strip() != call_key]
    removed = len(rows) - len(kept)
    with open(ANN_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in kept:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return removed


def remove_row(call_key, t_start):
    """Undo: rewrite annotations.csv without this call's given start."""
    if not os.path.exists(ANN_CSV):
        return
    with open(ANN_CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows
            if not ((r.get("call") or "").strip() == call_key
                    and int(float(r.get("start") or -1)) == int(t_start))]
    with open(ANN_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in kept:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def play(clip):
    try:
        sd.stop()
        sd.play(clip, SR)
    except Exception as e:
        print(f"   (audio playback failed: {e})")


# ── blind second-annotation pass (inter-annotator agreement) ─────────────────
def blind_pass(call_key, playback, sr):
    """Replay every labeled (non-SKIP) window of this call WITHOUT showing the
    stored label; record this annotator's answer to annotations_second.csv.
    Used to measure inter-annotator agreement via compare_annotators.py."""
    rows = []
    if os.path.exists(ANN_CSV):
        with open(ANN_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if ((r.get("call") or "").strip() == call_key
                        and (r.get("label") or "").strip() in LABEL_MAP.values()):
                    try:
                        rows.append({
                            "start": int(float(r["start"])),
                            "end":   float(r.get("end") or 0),
                            "text":  (r.get("text") or "").strip(),
                        })
                    except (ValueError, KeyError):
                        pass
    rows.sort(key=lambda x: x["start"])

    done2 = set()
    if os.path.exists(SECOND_CSV):
        with open(SECOND_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r.get("call") or "").strip() == call_key:
                    try:
                        done2.add(int(float(r["start"])))
                    except (ValueError, KeyError):
                        pass

    todo = [r for r in rows if r["start"] not in done2]
    print(f"\nBlind pass — {len(rows)} labeled segments in this call, "
          f"{len(done2)} already done, {len(todo)} to go.")
    print("(Existing labels are hidden — answer from the audio only.)")
    if not todo:
        print("Nothing to do for this call.")
        return

    print("=" * 64)
    print("  1=Negative  2=Positive  3=Neutral   s=skip  r=replay  q=quit")
    print("=" * 64)

    i = 0
    while i < len(todo):
        seg = todo[i]
        t0, t1 = seg["start"], seg["end"] or seg["start"] + WINDOW
        clip = playback[int(t0 * sr): int(t1 * sr)]

        print(f"\n── Segment [{t0:>4}s – {int(t1):>4}s]   ({i+1}/{len(todo)})")
        if seg["text"]:
            print(f"   ASR: {seg['text'][:90]}")
        play(clip)

        while True:
            key = input("   label [1/2/3 s r q]: ").strip().lower()
            if key == "r":
                play(clip); continue
            if key == "q":
                sd.stop()
                print(f"\nSaved to {SECOND_CSV} — resume anytime.")
                return
            if key == "s":
                i += 1; break
            if key in LABEL_MAP:
                write_header = not os.path.exists(SECOND_CSV) or os.path.getsize(SECOND_CSV) == 0
                with open(SECOND_CSV, "a", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=SECOND_FIELDS)
                    if write_header:
                        w.writeheader()
                    w.writerow({"call": call_key, "start": t0, "label": LABEL_MAP[key]})
                print(f"   ✔ recorded")
                i += 1; break
            print("   invalid — 1/2/3, s, r, q")

    sd.stop()
    print(f"\nDone — {len(todo)} segments recorded to {SECOND_CSV}")
    print("Run:  python scripts/compare_annotators.py")


# ── fine-emotion pass over existing Negative labels ──────────────────────────
def fine_pass(call_key, playback, sr):
    """Replay only the already-labeled Negative segments of this call and collect
    the fine sub-emotion. Coarse labels are never touched. Resumable: segments
    already in fine_labels.csv are skipped."""
    # Negative rows for this call from annotations.csv
    rows = []
    if os.path.exists(ANN_CSV):
        with open(ANN_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if ((r.get("call") or "").strip() == call_key
                        and (r.get("label") or "").strip() == "Negative"):
                    try:
                        rows.append({
                            "start": int(float(r["start"])),
                            "end":   float(r.get("end") or 0),
                            "text":  (r.get("text") or "").strip(),
                        })
                    except (ValueError, KeyError):
                        pass
    rows.sort(key=lambda x: x["start"])

    fine_done = set()
    if os.path.exists(FINE_CSV):
        with open(FINE_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r.get("call") or "").strip() == call_key:
                    try:
                        fine_done.add(int(float(r["start"])))
                    except (ValueError, KeyError):
                        pass

    todo = [r for r in rows if r["start"] not in fine_done]
    print(f"\nFine pass — {len(rows)} Negative segments in this call, "
          f"{len(fine_done)} already fine-labeled, {len(todo)} to do.")
    if not todo:
        print("Nothing to do for this call.")
        return

    print("=" * 64)
    print("  Sub-emotion:  a=anger  f=frustration  r(eplay)")
    print("                g=resignation  x=anxiety")
    print("                Enter=skip  u=Undo  q=Quit")
    print("=" * 64)
    # NOTE: 'r' is replay everywhere in this tool, so resignation gets 'g'.
    fine_keys = {"a": "anger", "f": "frustration", "g": "resignation", "x": "anxiety"}

    counts = {v: 0 for v in fine_keys.values()}
    history = []
    i = 0
    while i < len(todo):
        seg = todo[i]
        t0, t1 = seg["start"], seg["end"] or seg["start"] + WINDOW
        clip = playback[int(t0 * sr): int(t1 * sr)]

        print(f"\n── Negative segment [{t0:>4}s – {int(t1):>4}s]   ({i+1}/{len(todo)})")
        if seg["text"]:
            print(f"   text: {seg['text'][:90]}")
        play(clip)

        while True:
            key = input("   sub-emotion [a/f/g/x  Enter=skip  r  u  q]: ").strip().lower()
            if key == "r":
                play(clip); continue
            if key == "q":
                sd.stop()
                print("\nSession summary:", {k: v for k, v in counts.items() if v})
                print(f"File: {FINE_CSV}")
                return
            if key == "u":
                if history:
                    last = history.pop()
                    remove_fine_rows(call_key, last)
                    i = max(0, i - 1)
                    print(f"   ↩ removed fine label at {last}s")
                else:
                    print("   nothing to undo")
                break
            if key == "":
                print("   ⏭ skipped")
                i += 1
                break
            if key in fine_keys:
                append_fine_row(call_key, t0, fine_keys[key])
                counts[fine_keys[key]] += 1
                history.append(t0)
                print(f"   ✔ {fine_keys[key]}")
                i += 1
                break
            print("   invalid — a/f/g/x, Enter, r, u, q")

    sd.stop()
    print("\nDone with this call:", {k: v for k, v in counts.items() if v})
    print(f"Appended to {FINE_CSV}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--call", required=True, help="Path to the raw call audio file")
    ap.add_argument("--channel", type=int, default=0,
                    help="Caller channel (default 0). Use -1 for mono/pre-mixed.")
    ap.add_argument("--relabel", action="store_true",
                    help="Re-label this call from scratch, REPLACING any existing "
                         "labels for it (use to redo old text-based labels by ear).")
    ap.add_argument("--fine-pass", action="store_true",
                    help="Fine-emotion pass: replay ONLY the already-labeled Negative "
                         "segments of this call and ask just the sub-emotion "
                         "(anger/frustration/resignation/anxiety). Coarse labels untouched.")
    ap.add_argument("--blind-pass", action="store_true",
                    help="Second-annotator pass: replay all labeled segments of this "
                         "call with the stored labels HIDDEN; answers go to "
                         "annotations_second.csv for inter-annotator agreement.")
    args = ap.parse_args()

    if not os.path.isfile(args.call):
        print(f"File not found: {args.call}"); sys.exit(1)

    call_key = call_key_from_path(args.call)
    print(f"\nCall: {call_key}")
    print_batch_progress(call_key)

    if args.relabel:
        removed = remove_all_for_call(call_key)
        remove_fine_rows(call_key)
        print(f"Re-label mode: cleared {removed} existing label(s) for this call "
              f"(originals saved in annotations_original_textbased.csv).")

    # 1) playback audio (natural) + 2) transcription (preprocessed, matches pipeline)
    print("Extracting caller channel ...")
    ch = args.channel if args.channel >= 0 else None
    if ch is None:
        tmp = convert_channel(args.call, 0)  # mono source: c0 is the only channel
    else:
        tmp = convert_channel(args.call, ch)
    playback, sr = sf.read(tmp, dtype="float32")
    if sr != SR:
        print(f"  (warning: playback sr={sr}, expected {SR})")

    if args.blind_pass:
        blind_pass(call_key, playback, sr)
        return

    if args.fine_pass:
        fine_pass(call_key, playback, sr)
        return

    done = load_existing(call_key)

    duration  = len(playback) / sr
    n_windows = int(math.ceil(duration / WINDOW))

    # Work out what actually needs labeling BEFORE loading any model:
    # windows that are neither already labeled nor silent.
    n_silent = 0
    pending  = []
    for i in range(n_windows):
        t0 = i * WINDOW
        if int(t0) in done:
            continue
        clip = playback[int(t0 * sr): int(min((i + 1) * WINDOW, duration) * sr)]
        if clip.size == 0 or float(np.abs(clip).max()) < SILENCE:
            n_silent += 1
            continue
        pending.append(i)

    print(f"Windows: {n_windows} total — {len(done)} already labeled, "
          f"{n_silent} silent (auto-skip), {len(pending)} to label.")
    if not pending:
        mark_complete(call_key)
        print("✔ Call complete — nothing left to label, moving on.\n")
        return

    print("\nTranscribing with faster-whisper (full pass) ...")
    model, _ = demo.load_whisper()
    pp_audio, pp_sr = demo.preprocess_audio(tmp, denoise=True)
    words = demo.transcribe_full(pp_audio, model)
    demo.unload_whisper()
    print(f"  {len(words)} words recognised.\n")

    counts = {"Negative": 0, "Positive": 0, "Neutral": 0, "SKIP": 0}
    history = []  # appended (start) values for undo

    print("=" * 64)
    print("  Controls:  1=Negative  2=Positive  3=Neutral")
    print("             s=Skip  r=Replay  u=Undo  q=Save&Quit")
    print("=" * 64)

    i = 0
    while i < n_windows:
        t_start = i * WINDOW
        t_end   = min((i + 1) * WINDOW, duration)

        if int(t_start) in done:
            i += 1
            continue

        clip = playback[int(t_start * sr): int(t_end * sr)]
        if clip.size == 0 or float(np.abs(clip).max()) < SILENCE:
            i += 1
            continue  # silent window — nothing to label

        text = demo.text_for_window(words, t_start, t_end)

        print()
        print(f"── Segment [{int(t_start):>4}s – {int(t_end):>4}s]   "
              f"({i+1}/{n_windows})   labeled so far: "
              f"{sum(v for k,v in counts.items() if k!='SKIP')}")
        print(f"   ASR: {text if text else '(no speech recognised)'}")
        play(clip)

        while True:
            key = input("   label [1/2/3 s r u q]: ").strip().lower()

            if key == "r":
                play(clip); continue

            if key == "q":
                sd.stop()
                print("\nSaved. Summary for this session:")
                for k in ("Negative", "Neutral", "Positive", "SKIP"):
                    print(f"   {k:<9}: {counts[k]}")
                print(f"\nFile: {ANN_CSV}")
                return

            if key == "u":
                if history:
                    last = history.pop()
                    remove_row(call_key, last)
                    remove_fine_rows(call_key, last)
                    # adjust counts (best-effort: we don't store the label, recount cheaply)
                    print(f"   ↩ removed label at {last}s — re-labeling it next.")
                    # step back to that window
                    i = last // WINDOW
                else:
                    print("   nothing to undo")
                break

            if key == "s":
                # Persist the skip so resumes don't re-ask this window.
                # SKIP rows are ignored by all eval/training scripts
                # (they filter label ∈ {Positive, Neutral, Negative}).
                append_row(text, "SKIP", call_key, t_start, t_end)
                counts["SKIP"] += 1
                history.append(int(t_start))
                print("   ⏭ skipped")
                i += 1
                break

            if key in LABEL_MAP:
                label = LABEL_MAP[key]
                append_row(text, label, call_key, t_start, t_end)
                counts[label] += 1
                history.append(int(t_start))
                print(f"   ✔ {label}")

                # Optional fine-grained sub-emotion for Negative — ground truth
                # for the XAI layer. Enter skips; same listening pass, no extra cost.
                if label == "Negative":
                    while True:
                        sub = input("   sub-emotion? [a]nger [f]rustration "
                                    "[g]resignation [x]anxiety [r]eplay  Enter=skip: ").strip().lower()
                        if sub == "r":
                            play(clip); continue
                        if sub in FINE_MAP:
                            append_fine_row(call_key, t_start, FINE_MAP[sub])
                            print(f"   ✔ fine: {FINE_MAP[sub]}")
                        break

                i += 1
                break

            print("   invalid — use 1/2/3, s, r, u, q")

    sd.stop()
    mark_complete(call_key)
    print("\n" + "=" * 64)
    print(f"  Done with {call_key}")
    for k in ("Negative", "Neutral", "Positive", "SKIP"):
        print(f"   {k:<9}: {counts[k]}")
    print(f"  Appended to {ANN_CSV}")
    print_batch_progress(call_key)


if __name__ == "__main__":
    main()
