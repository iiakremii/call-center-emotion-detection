"""
finetune_tunibert.py
Fine-tune AhmedBou/TuniBert on the in-domain call-center labels.

Baseline TuniBERT alone scores kappa ~0.107 (worse than always-Neutral). It's a
social-media model; here we adapt it to telephone darija using the ear-based
labels. Honest evaluation = grouped 5-fold CV by CALL (a fold's test calls are
never seen in training), so the number reflects unseen-call performance.

Dataset: data/ground_truth/_text_dataset.json  (built from clean ASR text + labels)
Label map matches TuniBERT's head: Neutral=0, Positive=1, Negative=2.

Usage:
    python scripts/finetune_tunibert.py            # full 5-fold CV + final model
    python scripts/finetune_tunibert.py --smoke    # 1 fold, 1 epoch (memory test)
"""
import os, sys, json, argparse, warnings, numpy as np
warnings.filterwarnings("ignore")

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_JSON  = os.path.join(ROOT, "data", "ground_truth", "_text_dataset.json")
MODEL_ID   = "AhmedBou/TuniBert"
OUT_DIR    = os.path.join(ROOT, "models", "tunibert_finetuned")

LABEL2ID = {"Neutral": 0, "Positive": 1, "Negative": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
LABELS   = ["Positive", "Neutral", "Negative"]

MAX_LEN = 96


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    labs = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in labs)
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan")


def confusion(a, b):
    idx = {l: i for i, l in enumerate(LABELS)}
    m = [[0] * 3 for _ in range(3)]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    return m


def train_one(train_rows, epochs, lr=2e-5, batch=8, class_weights=None):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).to(dev)

    texts  = [r["text"] for r in train_rows]
    labels = [LABEL2ID[r["label"]] for r in train_rows]
    enc = tok(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    ds  = list(zip(enc["input_ids"], enc["attention_mask"], labels))

    def collate(b):
        ids = torch.stack([x[0] for x in b])
        am  = torch.stack([x[1] for x in b])
        ys  = torch.tensor([x[2] for x in b])
        return ids, am, ys

    dl = DataLoader(ds, batch_size=batch, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    cw = torch.tensor(class_weights, dtype=torch.float, device=dev) if class_weights else None
    lossfn = torch.nn.CrossEntropyLoss(weight=cw)

    model.train()
    for ep in range(epochs):
        for ids, am, ys in dl:
            ids, am, ys = ids.to(dev), am.to(dev), ys.to(dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(dev == "cuda")):
                out = model(input_ids=ids, attention_mask=am)
                loss = lossfn(out.logits, ys)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
    return model, tok


def predict(model, tok, rows, batch=16):
    import torch
    dev = next(model.parameters()).device
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            enc = tok([r["text"] for r in chunk], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt").to(dev)
            logits = model(**enc).logits
            for p in logits.argmax(-1).tolist():
                preds.append(ID2LABEL[p])
    return preds


def free(model):
    import torch, gc
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()

    from sklearn.model_selection import GroupKFold
    rows = json.load(open(DATA_JSON, encoding="utf-8"))
    groups = [r["call"] for r in rows]
    from collections import Counter
    print(f"Dataset: {len(rows)} clean text-label pairs, {len(set(groups))} calls")
    print(f"  dist: {dict(Counter(r['label'] for r in rows))}")

    # SQRT inverse-frequency class weights — mild lift for the rare Positive
    # class without the collapse that full inverse-frequency causes on 44 samples.
    cnt = Counter(LABEL2ID[r["label"]] for r in rows)
    n = len(rows)
    cw = [(n / (3 * cnt.get(i, 1))) ** 0.5 for i in range(3)]
    print(f"  class weights (Neu,Pos,Neg): {[round(w,2) for w in cw]}\n")

    n_splits = 2 if args.smoke else 5
    epochs   = 1 if args.smoke else args.epochs
    gkf = GroupKFold(n_splits=n_splits)

    y_true, y_pred = [], []
    for k, (tr, te) in enumerate(gkf.split(rows, groups=groups)):
        if args.smoke and k > 0:
            break
        train_rows = [rows[i] for i in tr]
        test_rows  = [rows[i] for i in te]
        print(f"  fold {k+1}/{n_splits}: train {len(train_rows)} / test {len(test_rows)} "
              f"({len(set(groups[i] for i in te))} held-out calls) ...", flush=True)
        model, tok = train_one(train_rows, epochs=epochs, class_weights=cw)
        preds = predict(model, tok, test_rows)
        free(model)
        y_true += [r["label"] for r in test_rows]
        y_pred += preds
        print(f"      fold kappa = {kappa([r['label'] for r in test_rows], preds):.4f}")

    acc = sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)
    print("\n" + "=" * 56)
    print("  FINE-TUNED TuniBERT — grouped CV (honest, unseen calls)")
    print("=" * 56)
    print(f"  n={len(y_true)}  accuracy={acc:.1%}  kappa={kappa(y_true, y_pred):.4f}")
    print("  baseline TuniBERT (no fine-tune) was kappa ~0.107")
    print("\n  confusion (rows=true, cols=pred):")
    m = confusion(y_true, y_pred)
    print("        " + "".join(f"{'P_'+l[:3]:>8}" for l in LABELS))
    for i, l in enumerate(LABELS):
        print(f"  T_{l[:3]:<4}" + "".join(f"{m[i][j]:>8}" for j in range(3)))

    if args.smoke:
        print("\n[smoke] OK — memory/run verified. Re-run without --smoke for full CV + final model.")
        return

    # ── train FINAL model on all data and save ───────────────────────────────
    print("\nTraining final model on all data ...", flush=True)
    model, tok = train_one(rows, epochs=epochs, class_weights=cw)
    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tok.save_pretrained(OUT_DIR)
    # keep the label mapping demo.py expects
    import json as _json
    with open(os.path.join(OUT_DIR, "label_map.json"), "w") as f:
        _json.dump({"LABEL_0": "Neutral", "LABEL_1": "Positive", "LABEL_2": "Negative"}, f)
    free(model)
    print(f"Saved fine-tuned model → {OUT_DIR}")


if __name__ == "__main__":
    main()
