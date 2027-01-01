"""
exp_ser.py
Experiment (A2): does a wav2vec2 speech-emotion model add signal on top of the
current 100-feature set (12 fusion + 88 eGeMAPS)? Special focus: the Positive class
(0% recall), since the SER model has a 'hap' (happy) output.

Adds 4 SER probabilities (neu/hap/ang/sad) per segment, LOCO comparison.
"""
import os, sys, csv, json, re, glob, warnings
import numpy as np
warnings.filterwarnings("ignore")
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fusion_features import features_from_report_segment
from metrics_util import report, cohen_kappa
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

LABELS = ["Positive", "Neutral", "Negative"]
WINDOW = 10
SER_ID = "superb/wav2vec2-base-superb-er"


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
        if "(" not in os.path.basename(p) and cid(p) == c:
            return p
    return None


def main():
    ann = load_ann()
    reports = latest_reports()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fe = AutoFeatureExtractor.from_pretrained(SER_ID)
    ser = AutoModelForAudioClassification.from_pretrained(SER_ID).to(dev).eval()

    base_X, ser_X, y, groups = [], [], [], []
    wav_cache = {}
    print("Extracting SER per segment ...", flush=True)
    for c, path in sorted(reports.items()):
        gold = ann.get(c, {})
        if not gold:
            continue
        wp = caller_wav(c)
        if wp is None:
            continue
        if c not in wav_cache:
            a, srr = sf.read(wp, dtype="float32")
            if a.ndim > 1: a = a[:, 0]
            wav_cache[c] = (a, srr)
        audio, srr = wav_cache[c]
        rep = json.load(open(path, encoding="utf-8"))
        for s in rep.get("segments", []):
            if s.get("skipped"):
                continue
            st = int(round(float(s["time_start"])))
            if st not in gold:
                continue
            chunk = audio[int(st * srr): int((st + WINDOW) * srr)]
            if len(chunk) < srr:
                continue
            try:
                with torch.no_grad():
                    inp = fe(chunk, sampling_rate=srr, return_tensors="pt").to(dev)
                    probs = ser(**inp).logits.softmax(-1)[0].cpu().tolist()
            except Exception:
                probs = [0.0, 0.0, 0.0, 0.0]
            base_X.append(features_from_report_segment(s))   # 100 feats (incl. eGeMAPS)
            ser_X.append(probs)
            y.append(gold[st]); groups.append(c)

    base_X = np.array(base_X); ser_X = np.nan_to_num(np.array(ser_X))
    y = np.array(y); groups = np.array(groups)
    comb_X = np.hstack([base_X, ser_X])
    print(f"  {len(y)} segments | base={base_X.shape[1]}f  ser={ser_X.shape[1]}f  "
          f"combined={comb_X.shape[1]}f\n")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    def loco(X):
        mdl = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0)
        return cross_val_predict(mdl, X, y, groups=groups, cv=LeaveOneGroupOut())

    k_base = cohen_kappa(list(y), list(loco(base_X)))
    k_ser  = cohen_kappa(list(y), list(loco(ser_X)))
    report(list(y), list(loco(comb_X)),
           title="A2 SER — COMBINED (100 + 4 SER), leave-one-call-out",
           references=[("base 100feat", k_base), ("SER-only 4feat", k_ser),
                       ("human ceiling", 0.4553)])
    print("\n  Summary (LOCO kappa):")
    print(f"    current 100 features    {k_base:.4f}")
    print(f"    SER only (4 feats)      {k_ser:.4f}")
    print(f"    combined (104)          {cohen_kappa(list(y), list(loco(comb_X))):.4f}")
    print("  -> watch the Positive row above: did 'hap' rescue it?")


if __name__ == "__main__":
    main()
