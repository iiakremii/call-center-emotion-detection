"""
validate_complaint.py
Measure the complaint / "à examiner" flag against HUMAN ear-labels — turning the dashboard's
core triage signal from "trust me" into precision / recall.

The dashboard flags calls "à examiner" via an NLI complaint detector (a call is a complaint if ANY
10s segment scores ≥ 0.5) that has never been validated. This tool does that, honestly:

  label  — for each call it PLAYS the caller channel and you answer two yes/no questions BY EAR.
           Blind on purpose: no transcript and no model output are shown, so your judgment is
           independent of the ASR text the model itself read (reading that text would be circular —
           the same mistake that inflated the old 0.6895). Saved + resumable.
             Q1  Réclamation ?   (le client signale un problème / mécontentement)
             Q2  À examiner ?     (mérite l'attention du superviseur)
  score  — compares your labels to the model's is_complaint (NLI ≥ 0.5 on any segment) and is_review
           (the deployed rule: dominant négatif, OR ≥30% segments négatifs, OR complaint + ≥10% nég),
           printing precision / recall / F1 / accuracy + a confusion table for BOTH flags.

Usage:
  python scripts/validate_complaint.py label
  python scripts/validate_complaint.py score
"""
import os, sys, csv, json, glob, re, io, argparse, subprocess, tempfile
from collections import Counter

# soundfile + sounddevice are imported lazily inside the `label` phase only, so `score`
# (and CI) run without any audio hardware/PortAudio present.

# UTF-8 stdout/stdin (Arabic file names, French prompts) on Windows.
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stdin  = io.TextIOWrapper(sys.stdin.buffer,  encoding="utf-8")

ROOT    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL_CSV = os.path.join(ROOT, "data", "ground_truth", "complaint_validation.csv")
FIELDS  = ["call", "report", "true_complaint", "true_review"]
SR      = 16000
_CLASSES = ("Negative", "Neutral", "Positive")


# ── report discovery (latest demo_report per call) ───────────────────────────────
def cid(s):
    m = re.search(r"recording-1-(\d+)", s or "")
    return m.group(1) if m else None


def _has_text(rep) -> bool:
    if (rep.get("full_transcript") or "").strip():
        return True
    return any((s.get("asr_transcript") or "").strip() for s in rep.get("segments", []))


def latest_reports():
    """Per call, pick the most recent demo_report that ACTUALLY HAS a transcript (some
    re-analyses wrote text-less reports — using those makes both NLI and the LLM see nothing).
    Falls back to the newest report if none has text."""
    by_call = {}
    for p in glob.glob(os.path.join(ROOT, "outputs", "demo_report_*.json")):
        try:
            rep = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        c = cid(rep.get("source_file", ""))
        if c:
            by_call.setdefault(c, []).append((rep.get("generated_at", ""), p, rep))
    out = {}
    for c, lst in by_call.items():
        lst.sort(key=lambda x: x[0], reverse=True)          # newest first
        with_text = [x for x in lst if _has_text(x[2])]
        _, p, rep = (with_text or lst)[0]
        out[c] = (p, rep)
    return out


def find_audio(report):
    """Resolve the call's audio file on disk (caller side preferred, never the _agent split)."""
    src = (report.get("source_file") or "").replace("\\", "/")
    cands = []
    if src:
        cands.append(src if os.path.isabs(src) else os.path.join(ROOT, src))
    c = cid(src)
    if c:
        for d in ("data/raw_calls", "data/processed_calls"):
            for p in glob.glob(os.path.join(ROOT, d, f"*{c}*")):
                b = os.path.basename(p).lower()
                if b.endswith((".wav", ".pcm", ".ulaw")) and "_agent" not in b:
                    cands.append(p)
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


# ── model predictions (recomputed from the report, mirroring the deployed logic) ─
def model_complaint(segments, threshold: float = 0.5):
    """Mirror of pipeline_runner._aggregate_complaint: complaint if ANY segment scores ≥ 0.5
    (or fired the NLI complaint rule)."""
    n = 0
    for s in segments:
        if s.get("skipped"):
            continue
        sc = float(s.get("nli_complaint_score") or 0.0)
        if sc >= threshold or s.get("fusion_rule") == "rule_nli_complaint":
            n += 1
    return n > 0, n


def model_review(report, neg_threshold: float = 0.30, complaint_floor: float = 0.10):
    """Mirror of dashboard analytics.is_review on the demo-report data."""
    segs = [s for s in report.get("segments", []) if not s.get("skipped") and s.get("final_emotion")]
    counts = Counter(s["final_emotion"] for s in segs)
    active = sum(counts[k] for k in _CLASSES)
    neg = counts.get("Negative", 0) / active if active else 0.0
    dom = counts.most_common(1)[0][0] if counts else None
    is_compl, _ = model_complaint(report.get("segments", []))
    review = (dom == "Negative") or (neg >= neg_threshold) or (is_compl and neg >= complaint_floor)
    return review, round(neg, 3), dom, is_compl


# ── playback (caller channel via ffmpeg, like annotate_audio.py) ─────────────────
def convert_channel(path, channel=0):
    tmp = os.path.join(tempfile.gettempdir(), "complaint_playback.wav")
    cmd = ["ffmpeg", "-y", "-i", path, "-af", f"pan=mono|c0=c{channel}",
           "-ar", str(SR), "-sample_fmt", "s16", tmp]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:                       # mono source fallback
        cmd = ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", tmp]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr[-300:])
    return tmp


def play(clip, sr):
    try:
        import sounddevice as sd
        sd.stop(); sd.play(clip, sr)
    except Exception as e:
        print(f"   (lecture audio impossible: {e})")


def _stop():
    try:
        import sounddevice as sd
        sd.stop()
    except Exception:
        pass


# ── label CSV I/O ────────────────────────────────────────────────────────────────
def load_done():
    done = set()
    if os.path.exists(VAL_CSV):
        with open(VAL_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r.get("true_complaint") or "").strip() != "":
                    done.add((r.get("call") or "").strip())
    return done


def append_row(call, report, complaint, review):
    write_header = not os.path.exists(VAL_CSV) or os.path.getsize(VAL_CSV) == 0
    os.makedirs(os.path.dirname(VAL_CSV), exist_ok=True)
    with open(VAL_CSV, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            w.writeheader()
        w.writerow({"call": call, "report": report,
                    "true_complaint": int(complaint), "true_review": int(review)})


# ── phase: label ─────────────────────────────────────────────────────────────────
def ask(prompt, clip, sr):
    while True:
        k = input(prompt + "  [o/n  r=rejouer s=passer q=quitter]: ").strip().lower()
        if k in ("o", "oui", "y", "yes"):  return True
        if k in ("n", "non", "no"):        return False
        if k == "r":  play(clip, sr); continue
        if k == "s":  return "skip"
        if k == "q":  return "quit"
        print("   réponds par o ou n (ou r / s / q)")


def phase_label():
    import soundfile as sf
    reports = latest_reports()
    items = []
    for c, (p, rep) in sorted(reports.items()):
        a = find_audio(rep)
        if a:
            items.append((c, os.path.basename(p), a))
    if not items:
        print("Aucun appel avec à la fois un demo_report et un audio sur disque."); return

    done = load_done()
    todo = [it for it in items if it[0] not in done]
    print(f"\n{len(items)} appels disponibles · {len(done)} déjà étiquetés · {len(todo)} à faire.")
    print("Méthode : juge À L'OREILLE (aucun texte ni sortie du modèle affichés).")
    print("  Réclamation = le client signale un problème / mécontentement.")
    print("  À examiner  = tu voudrais que le superviseur réécoute cet appel.")
    print("L'audio se lance automatiquement ; réponds dès que tu es sûr (pas besoin de tout écouter).\n")
    if not todo:
        print("Tout est déjà étiqueté. Lance :  python scripts/validate_complaint.py score"); return

    for idx, (c, report_name, audio) in enumerate(todo, 1):
        try:
            clip, sr = sf.read(convert_channel(audio, 0), dtype="float32")
        except Exception as e:
            print(f"[saut] {c}: erreur audio {e}"); continue
        dur = len(clip) / sr if sr else 0
        print("=" * 64)
        print(f"[{idx}/{len(todo)}] Appel {c}   (~{int(dur//60)}:{int(dur%60):02d})   {os.path.basename(audio)}")
        play(clip, sr)

        comp = ask("  Réclamation ?", clip, sr)
        if comp == "skip": _stop(); print("   ⏭ passé"); continue
        if comp == "quit": _stop(); print(f"\nEnregistré dans {VAL_CSV}. Reprends quand tu veux."); return
        rev = ask("  À examiner ?", clip, sr)
        if rev == "skip": _stop(); print("   ⏭ passé"); continue
        if rev == "quit": _stop(); print(f"\nEnregistré dans {VAL_CSV}. Reprends quand tu veux."); return

        append_row(c, report_name, comp, rev)
        _stop()
        print(f"   ✔ réclamation={'oui' if comp else 'non'} · examiner={'oui' if rev else 'non'}")

    _stop()
    print(f"\nTerminé. Lance :  python scripts/validate_complaint.py score")


# ── LLM complaint classifier (provider-agnostic, via scripts/llm_provider) ───────
SCRIPT_DIR = os.path.join(ROOT, "scripts")
LLM_CACHE  = os.path.join(ROOT, "outputs", "llm_complaint_cache.json")

_LLM_PROMPT = (
    "Tu es analyste dans un centre d'appel tunisien. Voici la transcription (approximative, issue "
    "d'un ASR imparfait) de ce que dit le CLIENT pendant un appel, en darija tunisien et français :\n\n"
    "«{text}»\n\n"
    "Le client exprime-t-il une RÉCLAMATION (un problème, une plainte, un mécontentement) ?\n"
    "Réponds STRICTEMENT par OUI ou NON au début, puis une raison très courte. "
    "Base-toi uniquement sur la transcription ci-dessus."
)


def _load_env():
    """Load dashboard/backend/.env so the harness uses the SAME key/model as the dashboard, then
    pick a sensible LLM_PROVIDER if none is set. Existing environment variables always win."""
    envp = os.path.join(ROOT, "dashboard", "backend", ".env")
    if os.path.exists(envp):
        for line in open(envp, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k, v = k.strip(), v.split("#", 1)[0].strip()
            if k and k not in os.environ:
                os.environ[k] = v
    if not os.environ.get("LLM_PROVIDER"):
        os.environ["LLM_PROVIDER"] = ("openrouter" if os.environ.get("OPENROUTER_API_KEY")
                                      else "gemini" if os.environ.get("GEMINI_API_KEY")
                                      else "ollama")


def _caller_text(report, max_chars=2000):
    """Caller transcript (token-thrifty: prefer the whole-call transcript, else concatenate
    non-silent segment transcripts; cap length)."""
    ft = (report.get("full_transcript") or "").strip()
    if ft:
        return ft[:max_chars]
    parts = [(s.get("asr_transcript") or "").strip()
             for s in report.get("segments", []) if not s.get("skipped")]
    return " ".join(p for p in parts if p)[:max_chars]


def llm_complaint(report):
    """Ask the configured LLM whether the call is a complaint.
    Returns (bool | None, reason). None = no usable answer (e.g. rate-limited) → excluded."""
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    import llm_provider
    text = _caller_text(report)
    if not text.strip():
        return False, "(transcription vide)"
    out = (llm_provider.generate(_LLM_PROMPT.format(text=text), max_tokens=80, temperature=0.0) or "").strip()
    if not out:
        return None, "(pas de réponse)"
    m = re.search(r"\b(oui|non)\b", out.lower())
    is_c = (m.group(1) == "oui") if m else out.lower().startswith("oui")
    return is_c, out.replace("\n", " ")[:120]


def _load_cache():
    if os.path.exists(LLM_CACHE):
        try:
            return json.load(open(LLM_CACHE, encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(cache):
    try:
        os.makedirs(os.path.dirname(LLM_CACHE), exist_ok=True)
        json.dump(cache, open(LLM_CACHE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    except Exception:
        pass


# ── phase: score ─────────────────────────────────────────────────────────────────
def _truth(v):
    return str(v).strip().lower() in ("1", "o", "oui", "y", "yes", "true")


def prf(pairs):
    tp = sum(1 for t, p in pairs if t and p)
    fp = sum(1 for t, p in pairs if not t and p)
    fn = sum(1 for t, p in pairs if t and not p)
    tn = sum(1 for t, p in pairs if not t and not p)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    acc  = (tp + tn) / len(pairs) if pairs else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, acc=acc, n=len(pairs))


def _print_metrics(title, m):
    print(f"\n  ── {title}  (n={m['n']}) ──")
    print(f"    Précision {m['precision']:.2f}   Rappel {m['recall']:.2f}   "
          f"F1 {m['f1']:.2f}   Exactitude {m['acc']:.2f}")
    print(f"    Confusion : VP={m['tp']}  FP={m['fp']}  FN={m['fn']}  VN={m['tn']}")


def phase_score(use_llm=False):
    if not os.path.exists(VAL_CSV):
        print("Aucune étiquette. Lance d'abord :  python scripts/validate_complaint.py label"); return
    with open(VAL_CSV, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("true_complaint") or "").strip() != ""]
    if not rows:
        print("CSV vide. Étiquette d'abord avec :  label"); return

    reports = latest_reports()
    llm_label, cache = None, {}
    if use_llm:
        _load_env()
        if SCRIPT_DIR not in sys.path:
            sys.path.insert(0, SCRIPT_DIR)
        import llm_provider
        llm_label = llm_provider.active_label()
        cache = _load_cache()
        print(f"\n  LLM réclamation via {llm_label} (1re fois ~{len(rows)*5}s ; ensuite en cache)…")

    comp_pairs, rev_pairs, llm_pairs, missing = [], [], [], 0
    print(f"\n  appel    réclam.(H/M-NLI)" + ("   LLM " if use_llm else "") + "  examiner(H/M)  %nég dom")
    print("  " + "-" * (74 if use_llm else 58))
    for r in rows:
        c = (r["call"] or "").strip()
        rep = None
        rp = os.path.join(ROOT, "outputs", (r.get("report") or "").strip())
        if os.path.isfile(rp):
            try: rep = json.load(open(rp, encoding="utf-8"))
            except Exception: rep = None
        if rep is None and c in reports:
            rep = reports[c][1]
        if rep is None:
            missing += 1; continue

        m_comp, _ = model_complaint(rep.get("segments", []))
        m_rev, neg, dom, _ = model_review(rep)
        h_comp, h_rev = _truth(r["true_complaint"]), _truth(r.get("true_review"))
        comp_pairs.append((h_comp, m_comp))
        rev_pairs.append((h_rev, m_rev))

        llm_cell = ""
        if use_llm:
            key = f"{c}|{llm_label}"
            if key not in cache:
                pred, reason = llm_complaint(rep)
                cache[key] = {"is_complaint": pred, "reason": reason}; _save_cache(cache)
            pred = cache[key]["is_complaint"]
            if pred is None:
                llm_cell = " n/a "
            else:
                llm_pairs.append((h_comp, bool(pred)))
                llm_cell = " oui " if pred else " non "

        yn = lambda b: "oui" if b else "non"
        flag = "" if (h_comp == m_comp and h_rev == m_rev) else "  ✗"
        print(f"  {c:<8} {yn(h_comp):>4}/{yn(m_comp):<4}" + (f"  {llm_cell:<5}" if use_llm else "")
              + f"   {yn(h_rev):>4}/{yn(m_rev):<4}  {int(round(neg*100)):>3}% {dom or '-'}{flag}")

    print("\n" + "=" * 64)
    print("  VALIDATION — humain (oreille) vs modèle")
    print("=" * 64)
    _print_metrics("Réclamation — NLI actuel (xlm-r ≥ 0.5)", prf(comp_pairs))
    if use_llm:
        _print_metrics(f"Réclamation — LLM ({llm_label})", prf(llm_pairs))
    _print_metrics("Drapeau « à examiner » (is_review déployé)", prf(rev_pairs))
    if missing:
        print(f"\n  ({missing} appel(s) sans rapport trouvé — ignoré(s).)")
    print(f"\n  n = {len(comp_pairs)} appels.  Étiquettes : {VAL_CSV}")


# ── main ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate the complaint / à-examiner flag by ear.")
    ap.add_argument("phase", choices=["label", "score"], help="label = ear-label ; score = metrics")
    ap.add_argument("--llm", action="store_true",
                    help="(score) add the LLM complaint classifier as a head-to-head column")
    args = ap.parse_args()
    if args.phase == "label":
        phase_label()
    else:
        phase_score(use_llm=args.llm)
