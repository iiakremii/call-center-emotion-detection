"""
compare_annotators.py
Inter-annotator agreement: your labels vs a second annotator's, on the same segments.

The headline output is Cohen's kappa between the two humans. This number is:
  1. proof of label quality (jury defense), and
  2. the realistic CEILING for any model trained on these labels — a model
     cannot agree with you more than another human does.

Second-annotator file: data/ground_truth/annotations_second.csv — produced by
the blind pass (`annotate_audio.py --blind-pass`), where the stored labels are
hidden and the second annotator answers from the audio alone.
Required columns (extra columns are ignored):  call, start, label
  - call : call name (any form containing the recording id, e.g.
           recording-1-0000065-... or just 0000065)
  - start: window start in seconds (0, 10, 20, ...)
  - label: Positive | Neutral | Negative   (SKIP rows are ignored)

Usage:
    python scripts/compare_annotators.py
    python scripts/compare_annotators.py path/to/other_file.csv
"""
import os, sys, csv, re
from collections import Counter

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MINE_CSV   = os.path.join(ROOT, "data", "ground_truth", "annotations.csv")
FRIEND_CSV = os.path.join(ROOT, "data", "ground_truth", "annotations_second.csv")
LABELS     = ["Positive", "Neutral", "Negative"]


def call_id(name):
    m = re.search(r"(\d{7})", name or "")
    return m.group(1) if m else None


def load(path):
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cid   = call_id((r.get("call") or "").strip())
            label = (r.get("label") or "").strip().capitalize()
            if cid is None or label not in LABELS:
                continue
            try:
                start = int(float(r.get("start") or -1))
            except ValueError:
                continue
            if start >= 0:
                out[(cid, start)] = label
    return out


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    labs = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labs)
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan")


def main():
    friend_path = sys.argv[1] if len(sys.argv) > 1 else FRIEND_CSV
    if not os.path.exists(friend_path):
        print(f"Second-annotator file not found: {friend_path}")
        print("Expected CSV with columns: call, start, label")
        sys.exit(1)

    mine   = load(MINE_CSV)
    friend = load(friend_path)

    common = sorted(set(mine) & set(friend))
    if not common:
        print("No overlapping (call, start) segments between the two files.")
        print(f"  yours: {len(mine)} labels | friend: {len(friend)} labels")
        sys.exit(1)

    a = [mine[k] for k in common]
    b = [friend[k] for k in common]

    agree = sum(x == y for x, y in zip(a, b))
    kappa = cohen_kappa(a, b)
    interp = ("Almost perfect" if kappa > 0.80 else "Substantial" if kappa > 0.60
              else "Moderate" if kappa > 0.40 else "Fair" if kappa > 0.20 else "Slight")

    print("=" * 56)
    print("  INTER-ANNOTATOR AGREEMENT")
    print("=" * 56)
    print(f"  Overlapping segments : {len(common)}")
    print(f"  Raw agreement        : {agree}/{len(common)}  ({agree/len(common):.1%})")
    print(f"  Cohen's kappa        : {kappa:.4f}  ({interp})")
    print()
    print("  Confusion (rows = you, cols = friend):")
    idx = {l: i for i, l in enumerate(LABELS)}
    m = [[0] * 3 for _ in range(3)]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    print("            " + "".join(f"{l[:3]:>8}" for l in LABELS))
    for i, l in enumerate(LABELS):
        print(f"  {l:<10}" + "".join(f"{m[i][j]:>8}" for j in range(3)))

    dis = [(k, mine[k], friend[k]) for k in common if mine[k] != friend[k]]
    if dis:
        print(f"\n  Disagreements ({len(dis)}):")
        for (cid, start), me, fr in dis:
            print(f"    call {cid} @ {start:>4}s   you={me:<9} friend={fr}")

    print()
    print("  Interpretation: this kappa is the realistic CEILING for any model")
    print("  trained on these labels (a model can't out-agree a second human).")


if __name__ == "__main__":
    main()
