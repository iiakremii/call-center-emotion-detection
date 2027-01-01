"""
exp_egemaps.py
Experiment (A1): does adding eGeMAPS acoustic features beat the 0.40 ceiling?

For each labeled segment: pull the existing 12 fusion features from its report AND
extract 88 eGeMAPS features from the caller audio for that 10s window. Compare three
feature sets under leave-one-call-out CV (honest), with the full metric suite.

If the combined set wins, we integrate eGeMAPS into demo.py + retrain.
"""
import os, sys, csv, json, re, glob, warnings
import numpy as np
warnings.filterwarnings("ignore")
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fusion_features import features_from_report_segment
from metrics_util import report, cohen_kappa, macro_f1
import soundfile as sf
import opensmile

LABELS = ["Positive", "Neutral", "Negative"]
WINDOW = 10


def cid(s):
    m = re.search(r"recording-1-(\d{7})", s or "")
    return m.group(1) if m else None


def load_ann():
    ann = defaultdict(dict)
    with open(os.path.join(ROOT, "data/ground_truth/annotations.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            c = cid(r.get("call") or ""); lab = (r.get("label") or "").strip()
            if c and lab in LABELS:
                try: ann[c][int(float(r.get("start") or -1))] = lab
                except ValueError: pass
    return ann


def latest_reports():
    best = {}
    for p in glob.glob(os.path.join(ROOT, "outputs/demo_report_*.json")):
        try: rep = json.load(open(p, encoding="utf-8"))
        except Exception: continue
        c = cid(rep.get("source_file", "")); g = rep.get("generated_at", "")
        if c and (c not in best or g > best[c][0]): best[c] = (g, p)
    return {c: p for c, (g, p) in best.items()}


def caller_wav(c):
    for p in glob.glob(os.path.join(ROOT, "data/processed_calls/recording-1-*_caller.wav")):
        if "(" in os.path.basename(p):
            continue
        if cid(p) == c:
            return p
    return None


def main():
    ann = latest = None
    ann = load_ann()
    reports = latest_reports()
    smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                            feature_level=opensmile.FeatureLevel.Functionals)

    base_X, ege_X, y, groups = [], [], [], []
    wav_cache = {}
    print("Extracting eGeMAPS per segment ...", flush=True)
    for c, path in sorted(reports.items()):
        gold = ann.get(c, {})
        if not gold:
            continue
        wp = caller_wav(c)
        if wp is None:
            print(f"  [skip] no caller wav for {c}")
            continue
        if c not in wav_cache:
            audio, sr = sf.read(wp, dtype="float32")
            if audio.ndim > 1:
                audio = audio[:, 0]
            wav_cache[c] = (audio, sr)
        audio, sr = wav_cache[c]
        rep = json.load(open(path, encoding="utf-8"))
        for s in rep.get("segments", []):
            if s.get("skipped"):
                continue
            st = int(round(float(s["time_start"])))
            if st not in gold:
                continue
            chunk = audio[int(st * sr): int((st + WINDOW) * sr)]
            if len(chunk) < sr:  # need >=1s
                continue
            try:
                ev = smile.process_signal(chunk, sr).to_numpy()[0]
            except Exception:
                continue
            base_X.append(features_from_report_segment(s))
            ege_X.append(ev)
            y.append(gold[st]); groups.append(c)

    base_X = np.array(base_X); ege_X = np.nan_to_num(np.array(ege_X))
    y = np.array(y); groups = np.array(groups)
    comb_X = np.hstack([base_X, ege_X])
    print(f"  {len(y)} segments, {len(set(groups))} calls | "
          f"base={base_X.shape[1]}f  egemaps={ege_X.shape[1]}f  combined={comb_X.shape[1]}f\n")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    def loco(X):
        mdl = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0)
        return cross_val_predict(mdl, X, y, groups=groups, cv=LeaveOneGroupOut())

    sets = {
        "BASELINE (12 fusion feats)":  base_X,
        "eGeMAPS only (88 feats)":     ege_X,
        "COMBINED (12 + 88)":          comb_X,
    }
    kappas = {}
    for name, X in sets.items():
        yp = loco(X)
        kappas[name] = cohen_kappa(list(y), list(yp))

    # full report on the combined set, with the others as context
    refs = [(k.split()[0].lower(), v) for k, v in kappas.items()]
    refs.append(("human ceiling", 0.4553))
    report(list(y), list(loco(comb_X)),
           title="A1 eGeMAPS — COMBINED, leave-one-call-out", references=refs)

    print("\n  Summary (LOCO kappa):")
    for name, k in kappas.items():
        print(f"    {name:<28} {k:.4f}")
    print(f"    {'human ceiling':<28} 0.4553")


if __name__ == "__main__":
    main()
