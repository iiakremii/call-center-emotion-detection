"""
validate_llm.py
Measures the BEFORE/AFTER quality of the LLM call-summary (llm_agent.summarize_call),
so the grounding fix (commit e481b83) becomes a NUMBER instead of "looks better".

Method (human-in-the-loop, blind):
  1. init     — pick ~8 calls; you write the TRUE topic + one-line reason by ear.
  2. generate — runs BOTH the OLD (pre-grounding) and NEW (grounded) summary on each call.
  3. score    — shows the two summaries in random order (you don't know which is which);
                you mark each: topic correct? invented fact?  Moment-grounding is auto-checked
                (does the claimed critical-moment timestamp match the real peak-stress one?).
  Then it prints hallucination rate + topic accuracy, OLD vs NEW.

Usage:
  python scripts/validate_llm.py init
  # ... edit data/ground_truth/llm_validation.csv: fill true_topic + true_reason ...
  python scripts/validate_llm.py generate     # needs Ollama running (ollama serve)
  python scripts/validate_llm.py score
"""
import os, sys, csv, json, glob, re, io, random, subprocess, importlib.util

# UTF-8 stdout (Arabic peak-transcript text, French output) on Windows.
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stdin  = io.TextIOWrapper(sys.stdin.buffer,  encoding="utf-8")

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT_DIR = os.path.join(ROOT, "scripts")
VAL_CSV    = os.path.join(ROOT, "data", "ground_truth", "llm_validation.csv")
OUT_DIR    = os.path.join(ROOT, "outputs", "llm_validation")
SCORES_CSV = os.path.join(OUT_DIR, "scores.csv")

# The commit just BEFORE the grounding change (e481b83) = the OLD baseline summary.
OLD_REF = "e481b83~1"

# 8 calls chosen for emotional variety (angry / mixed / calm). Edit freely in the CSV.
DEFAULT_CALLS = ["0000056", "0000057", "0000066", "0000091",
                 "0000084", "0000062", "0000061", "0000069"]

PEAK_TOL_S = 15   # a claimed critical-moment within this many seconds of the real peak = grounded


# ── report discovery ─────────────────────────────────────────────────────────────
def cid(s):
    m = re.search(r"recording-1-(\d+)", s or "")
    return m.group(1) if m else None

def latest_reports():
    """Map call id -> (path, report dict) for the most recent demo_report per call."""
    best = {}
    for p in glob.glob(os.path.join(ROOT, "outputs", "demo_report_*.json")):
        try:
            rep = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        c, g = cid(rep.get("source_file", "")), rep.get("generated_at", "")
        if c and (c not in best or g > best[c][0]):
            best[c] = (g, p, rep)
    return {c: (p, rep) for c, (g, p, rep) in best.items()}

def true_peak(rep):
    """Real peak-stress segment (timestamp, transcript) — the ground truth for moment-grounding."""
    segs = [s for s in rep.get("segments", []) if not s.get("skipped")]
    if not segs:
        return None, ""
    def stress(s):
        return float(s.get("stress_score", s.get("prosody", {}).get("tonal_stress_score", 0)) or 0)
    pk = max(segs, key=stress)
    return pk.get("time_start", pk.get("start", 0)), (pk.get("asr_transcript") or "")[:80]


# ── module loading (NEW = working tree, OLD = git ref) ───────────────────────────
def load_module_from_source(src, name):
    tmp = os.path.join(SCRIPT_DIR, f"_{name}.py")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name, tmp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, tmp

def load_new():
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)
    import llm_agent
    return llm_agent

def load_old():
    src = subprocess.check_output(["git", "show", f"{OLD_REF}:scripts/llm_agent.py"],
                                  cwd=ROOT).decode("utf-8")
    return load_module_from_source(src, "llm_agent_old")


# ── phase: init ──────────────────────────────────────────────────────────────────
def phase_init():
    reports = latest_reports()
    rows, existing = [], {}
    if os.path.exists(VAL_CSV):
        with open(VAL_CSV, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                existing[r["call"]] = r

    for c in DEFAULT_CALLS:
        if c not in reports:
            print(f"  [skip] {c}: no demo_report found"); continue
        prev = existing.get(c, {})
        rows.append({
            "call":        c,
            "report":      os.path.basename(reports[c][0]),
            "true_topic":  prev.get("true_topic", ""),
            "true_reason": prev.get("true_reason", ""),
        })

    os.makedirs(os.path.dirname(VAL_CSV), exist_ok=True)
    with open(VAL_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["call", "report", "true_topic", "true_reason"])
        w.writeheader(); w.writerows(rows)

    print(f"\n  Template written: {VAL_CSV}")
    print(f"  {len(rows)} calls. NOW fill 'true_topic' and 'true_reason' BY EAR for each row.")
    print("  Examples:")
    print("    true_topic  = facturation / installation / réclamation technique / résiliation / info")
    print("    true_reason = 'facturé deux fois pour le même mois' (une ligne, ce que dit l'appel)")
    print("  Then run:  python scripts/validate_llm.py generate")


# ── phase: generate ──────────────────────────────────────────────────────────────
def phase_generate():
    if not os.path.exists(VAL_CSV):
        print("  No CSV. Run:  python scripts/validate_llm.py init"); return
    with open(VAL_CSV, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("true_topic") or "").strip()]
    if not rows:
        print("  No rows with a filled 'true_topic'. Fill the CSV first."); return

    reports = latest_reports()
    new = load_new()
    old, old_tmp = load_old()
    os.makedirs(OUT_DIR, exist_ok=True)

    try:
        for i, r in enumerate(rows, 1):
            c = r["call"]
            if c not in reports:
                print(f"  [skip] {c}: report missing"); continue
            path, rep = reports[c]
            segs = new.get_segments(rep)
            pk_t, pk_txt = true_peak(rep)
            print(f"\n[{i}/{len(rows)}] call {c} — generating OLD + NEW summary ...")
            new_sum = new.summarize_call(segs, rep)
            old_sum = old.summarize_call(segs, rep)
            json.dump({
                "call": c, "report": os.path.basename(path),
                "true_topic": r["true_topic"], "true_reason": r["true_reason"],
                "true_peak_t": pk_t, "true_peak_text": pk_txt,
                "old_summary": old_sum, "new_summary": new_sum,
            }, open(os.path.join(OUT_DIR, f"{c}.json"), "w", encoding="utf-8"),
               ensure_ascii=False, indent=2)
            print(f"  saved {OUT_DIR}\\{c}.json")
    finally:
        if os.path.exists(old_tmp):
            os.remove(old_tmp)

    print(f"\n  Done. Now run:  python scripts/validate_llm.py score")


# ── phase: score ─────────────────────────────────────────────────────────────────
def ask_yn(q):
    while True:
        a = input(q + " (o/n): ").strip().lower()
        if a in ("o", "oui", "y", "yes"): return True
        if a in ("n", "non", "no"):       return False

def claimed_t(summary):
    """Pull a timestamp the summary claims as the critical moment (seconds)."""
    m = re.search(r"t\s*=\s*(\d+)\s*s", summary or "")
    if m: return int(m.group(1))
    m = re.search(r"(\d+)\s*(?:ème|e)?\s*seconde", summary or "")
    if m: return int(m.group(1))
    return None

def moment_grounded(summary, peak_t):
    t = claimed_t(summary)
    return (t is not None) and (peak_t is not None) and abs(t - float(peak_t)) <= PEAK_TOL_S

def phase_score():
    files = sorted(glob.glob(os.path.join(OUT_DIR, "*.json")))
    files = [f for f in files if os.path.basename(f) != "scores.csv"]
    if not files:
        print("  Nothing generated. Run:  python scripts/validate_llm.py generate"); return

    results = []   # (call, system, topic_correct, hallucination, moment_grounded)
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        systems = [("old", d["old_summary"]), ("new", d["new_summary"])]
        random.shuffle(systems)   # BLIND: you don't know which is which

        print("\n" + "=" * 70)
        print(f"  CALL {d['call']}")
        print(f"  SUJET RÉEL  : {d['true_topic']}")
        print(f"  RAISON RÉELLE: {d['true_reason']}")
        print(f"  (pic de stress réel mesuré: t={d['true_peak_t']:.0f}s)")
        print("=" * 70)

        for label, (sysname, summary) in zip(("A", "B"), systems):
            print(f"\n----- Système {label} -----")
            print(summary.strip())
            print("-" * 30)
            topic_ok = ask_yn(f"  [{label}] Le sujet annoncé est-il correct ?")
            halluc   = ask_yn(f"  [{label}] Contient un fait INVENTÉ (absent de l'appel) ?")
            grounded = moment_grounded(summary, d["true_peak_t"])
            results.append((d["call"], sysname, topic_ok, halluc, grounded))
            print(f"  → moment critique ancré (auto): {'oui' if grounded else 'non'}")

    # persist raw scores
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(SCORES_CSV, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["call", "system", "topic_correct", "hallucination", "moment_grounded"])
        for row in results:
            w.writerow([row[0], row[1], int(row[2]), int(row[3]), int(row[4])])

    # aggregate
    def rate(sysname, idx):
        vals = [r[idx] for r in results if r[1] == sysname]
        return (sum(1 for v in vals if v) / len(vals) * 100) if vals else 0.0, len(vals)

    print("\n" + "=" * 70)
    print("  RÉSULTATS — BEFORE (old) vs AFTER (new)")
    print("=" * 70)
    print(f"  {'métrique':<28}{'OLD':>10}{'NEW':>10}")
    for name, idx, better_low in [("Sujet correct (%)", 2, False),
                                  ("Fait inventé / halluc. (%)", 3, True),
                                  ("Moment critique ancré (%)", 4, False)]:
        o, no = rate("old", idx); n, nn = rate("new", idx)
        arrow = ("↓ mieux" if better_low and n < o else
                 "↑ mieux" if (not better_low) and n > o else "=")
        print(f"  {name:<28}{o:>9.0f}%{n:>9.0f}%   {arrow}")
    print(f"\n  n = {len(files)} calls. Raw scores: {SCORES_CSV}")


# ── main ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else ""
    if   phase == "init":     phase_init()
    elif phase == "generate": phase_generate()
    elif phase == "score":    phase_score()
    else:
        print("Usage: python scripts/validate_llm.py [init|generate|score]")
