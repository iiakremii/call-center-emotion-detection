"""
metrics_util.py
Shared evaluation metrics so every script reports the SAME honest picture:
Cohen's kappa (kept central) + macro-F1 + balanced accuracy + per-class, with
context baselines (always-majority, and any references passed in).
"""
from collections import Counter

LABELS = ["Positive", "Neutral", "Negative"]


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    labs = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labs)
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan")


def per_class_f1(a, b, labels=LABELS):
    out = {}
    for c in labels:
        tp = sum(x == c and y == c for x, y in zip(a, b))
        fp = sum(x != c and y == c for x, y in zip(a, b))
        fn = sum(x == c and y != c for x, y in zip(a, b))
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        out[c] = (p, r, f, sum(1 for x in a if x == c))
    return out


def macro_f1(a, b, labels=LABELS):
    pc = per_class_f1(a, b, labels)
    return sum(pc[c][2] for c in labels) / len(labels)


def balanced_accuracy(a, b, labels=LABELS):
    # mean per-class recall
    recs = []
    for c in labels:
        tp = sum(x == c and y == c for x, y in zip(a, b))
        n = sum(1 for x in a if x == c)
        if n:
            recs.append(tp / n)
    return sum(recs) / len(recs) if recs else 0.0


def accuracy(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a) if a else 0.0


def confusion(a, b, labels=LABELS):
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for x, y in zip(a, b):
        if x in idx and y in idx:
            m[idx[x]][idx[y]] += 1
    return m


def report(y_true, y_pred, title="RESULT", references=None, labels=LABELS):
    """Pretty full report. `references` = list of (name, kappa) context lines."""
    k = cohen_kappa(y_true, y_pred)
    interp = ("Almost perfect" if k > 0.80 else "Substantial" if k > 0.60
              else "Moderate" if k > 0.40 else "Fair" if k > 0.20
              else "Slight" if k > 0 else "Poor")
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print(f"  n = {len(y_true)}")
    print(f"  Cohen's kappa     : {k:.4f}  ({interp})   <- primary")
    print(f"  Macro-F1          : {macro_f1(y_true, y_pred):.4f}")
    print(f"  Balanced accuracy : {balanced_accuracy(y_true, y_pred):.4f}")
    print(f"  Accuracy          : {accuracy(y_true, y_pred):.1%}")

    # context baselines
    maj = Counter(y_true).most_common(1)[0][0]
    maj_pred = [maj] * len(y_true)
    print("\n  Context:")
    print(f"    always-'{maj}'   kappa=0.0000  acc={accuracy(y_true, maj_pred):.1%}")
    for name, kref in (references or []):
        print(f"    {name:<18} kappa={kref:.4f}")

    print("\n  Per-class:")
    print(f"  {'class':<10}{'prec':>7}{'rec':>7}{'f1':>7}{'n':>6}")
    for c, (p, r, f, n) in per_class_f1(y_true, y_pred, labels).items():
        print(f"  {c:<10}{p:>7.3f}{r:>7.3f}{f:>7.3f}{n:>6}")

    print("\n  Confusion (rows=true, cols=pred):")
    m = confusion(y_true, y_pred, labels)
    print("        " + "".join(f"{'P_'+l[:3]:>8}" for l in labels))
    for i, l in enumerate(labels):
        print(f"  T_{l[:3]:<4}" + "".join(f"{m[i][j]:>8}" for j in range(len(labels))))
    return k
