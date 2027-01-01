"""
exp_lexicon.py
Experiment: does a positive-word lexicon feature rescue the Positive class (0% recall)?

Positive in this data is LEXICAL (a customer says "merci / شكرا / يعيشك"), not acoustic
(their voice is calm = neutral). So add lexicon features on top of the 100-feature set
and check the Positive row under leave-one-call-out.
"""
import os, sys, csv, json, re, glob, warnings
import numpy as np
warnings.filterwarnings("ignore")
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fusion_features import features_from_report_segment
from metrics_util import report, cohen_kappa

LABELS = ["Positive", "Neutral", "Negative"]

# Tunisian darija + French gratitude / satisfaction / resolution markers.
POSITIVE_LEXICON = [
    "مرسي", "مارسي", "مارسيي", "merci", "بوكو", "beaucoup", "parfait", "سوبير", "super",
    "شكرا", "نشكرك", "يعيشك", "عيشك", "بركاللا", "تبارك",
    "باهي", "باهية", "بياهي", "مزيان", "مزيانة",
    "الحمد", "حمدلله", "نعيشو",
    "تحل", "تحلت", "تحلو", "صلح", "تصلح",
    "سلامة", "بسلامة",   # warm closings
]


def cid(s):
    m = re.search(r"recording-1-(\d{7})", s or "")
    return m.group(1) if m else None


def lexicon_feats(text):
    t = text or ""
    hits = sum(1 for w in POSITIVE_LEXICON if w in t)
    return [float(hits), 1.0 if hits > 0 else 0.0]   # count, presence


def main():
    ann = defaultdict(dict)
    with open(os.path.join(ROOT, "data/ground_truth/annotations.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            c = cid(r.get("call") or ""); lab = (r.get("label") or "").strip()
            if c and lab in LABELS:
                try: ann[c][int(float(r.get("start") or -1))] = lab
                except ValueError: pass
    best = {}
    for p in glob.glob(os.path.join(ROOT, "outputs/demo_report_*.json")):
        try: rep = json.load(open(p, encoding="utf-8"))
        except Exception: continue
        c = cid(rep.get("source_file", "")); g = rep.get("generated_at", "")
        if c and (c not in best or g > best[c][0]): best[c] = (g, p)

    base_X, lex_X, y, groups = [], [], [], []
    pos_with_word = pos_total = 0
    for c, (g, path) in sorted(best.items()):
        gold = ann.get(c, {})
        if not gold: continue
        rep = json.load(open(path, encoding="utf-8"))
        for s in rep.get("segments", []):
            if s.get("skipped"): continue
            st = int(round(float(s["time_start"])))
            if st not in gold: continue
            lf = lexicon_feats(s.get("asr_transcript", ""))
            base_X.append(features_from_report_segment(s))
            lex_X.append(lf)
            y.append(gold[st]); groups.append(c)
            if gold[st] == "Positive":
                pos_total += 1
                if lf[1] > 0: pos_with_word += 1

    base_X = np.array(base_X); lex_X = np.array(lex_X)
    y = np.array(y); groups = np.array(groups)
    comb_X = np.hstack([base_X, lex_X])
    print(f"  {len(y)} segments | base={base_X.shape[1]}f + lexicon=2f")
    print(f"  Positive segments with a detected positive word: "
          f"{pos_with_word}/{pos_total} ({pos_with_word/max(pos_total,1):.0%})\n")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

    def loco(X):
        mdl = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0)
        return cross_val_predict(mdl, X, y, groups=groups, cv=LeaveOneGroupOut())

    k_base = cohen_kappa(list(y), list(loco(base_X)))
    report(list(y), list(loco(comb_X)),
           title="LEXICON — base 100 + positive lexicon, leave-one-call-out",
           references=[("base (no lexicon)", k_base), ("human ceiling", 0.4553)])


if __name__ == "__main__":
    main()
