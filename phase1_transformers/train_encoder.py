"""Train and evaluate the encoder-only (BERT-style) classifier.

Run from the repo root:   python -m phase1_transformers.train_encoder
Outputs (phase1_transformers/outputs/): encoder_best.pt, encoder_history.json,
encoder_loss.png (train/val loss + val accuracy), encoder_results.json, encoder_sanity.txt
"""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from phase1_transformers.models import EncoderClassifier
from phase1_transformers.tokenizer import SimpleTokenizer, pad_batch

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
LABELS = ["NLP", "CV", "ML"]
EPOCHS, BATCH, LR, WARMUP, WEIGHT_DECAY, DROPOUT, SEED = 15, 64, 5e-4, 100, 0.01, 0.1, 42


def load_split(df, split, tok, max_len):
    d = df[df["split"] == split]
    X = [tok.encode(a, max_len=max_len, add_cls=True) for a in d["abstract"]]
    y = torch.tensor([LABELS.index(l) for l in d["label"]])
    return X, y, d.reset_index(drop=True)


def batches(X, y, bs, pad_id, shuffle):
    idx = list(range(len(X)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        yield pad_batch([X[j] for j in b], pad_id), y[b]


@torch.no_grad()
def evaluate(model, X, y, device, pad_id, loss_fn):
    model.eval()
    total, preds = 0.0, []
    for xb, yb in batches(X, y, 128, pad_id, False):
        logits = model(xb.to(device))
        total += loss_fn(logits, yb.to(device)).item() * len(yb)
        preds.append(logits.argmax(-1).cpu())
    preds = torch.cat(preds)
    return total / len(y), (preds == y).float().mean().item(), preds


def confusion(y, preds, n):
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(y.tolist(), preds.tolist()):
        m[t, p] += 1
    return m


def macro_f1(m):
    f1s = []
    for c in range(len(m)):
        tp, fp, fn = m[c, c], m[:, c].sum() - m[c, c], m[c, :].sum() - m[c, c]
        p, r = tp / (tp + fp + 1e-9), tp / (tp + fn + 1e-9)
        f1s.append(2 * p * r / (p + r + 1e-9))
    return float(np.mean(f1s)), [float(f) for f in f1s]


@torch.no_grad()
def predict_text(model, tok, text, device, max_len):
    model.eval()
    ids = pad_batch([tok.encode(text, max_len=max_len, add_cls=True)], tok.pad_id).to(device)
    probs = torch.softmax(model(ids), -1)[0].cpu()
    return LABELS[int(probs.argmax())], probs


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = {"d_model": 128, "n_layers": 2, "n_heads": 4, "max_seq_len": 128}
    cfg_path = ROOT.parent / "config.yaml"
    if cfg_path.exists():
        cfg.update(yaml.safe_load(cfg_path.read_text()).get("phase1", {}))
    max_len = cfg["max_seq_len"]

    tok = SimpleTokenizer.load(DATA / "tokenizer.json")
    df = pd.read_csv(DATA / "abstracts.csv")
    Xtr, ytr, _ = load_split(df, "train", tok, max_len)
    Xva, yva, _ = load_split(df, "val", tok, max_len)
    Xte, yte, dte = load_split(df, "test", tok, max_len)

    model = EncoderClassifier(len(tok), len(LABELS), cfg["d_model"], cfg["n_layers"], cfg["n_heads"],
                              d_ff=4 * cfg["d_model"], max_len=max_len, dropout=DROPOUT,
                              pad_id=tok.pad_id).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} | train/val/test = {len(Xtr)}/{len(Xva)}/{len(Xte)} | params = {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps_per_epoch = (len(Xtr) + BATCH - 1) // BATCH
    total_steps = EPOCHS * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / WARMUP, max(0.1, 1 - s / total_steps)))
    loss_fn = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_acc = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in batches(Xtr, ytr, BATCH, tok.pad_id, True):
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            running += loss.item() * len(yb); seen += len(yb)
        val_loss, val_acc, _ = evaluate(model, Xva, yva, device, tok.pad_id, loss_fn)
        history["train_loss"].append(running / seen)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"epoch {epoch:2d} | train loss {running / seen:.4f} | val loss {val_loss:.4f} | val acc {val_acc:.3f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": model.state_dict(), "cfg": cfg, "labels": LABELS,
                        "vocab_size": len(tok), "dropout": DROPOUT}, OUT / "encoder_best.pt")

    # ---- final evaluation on the held-out test split with the best checkpoint
    model.load_state_dict(torch.load(OUT / "encoder_best.pt", map_location=device)["model"])
    test_loss, test_acc, preds = evaluate(model, Xte, yte, device, tok.pad_id, loss_fn)
    cm = confusion(yte, preds, len(LABELS))
    f1_macro, f1_each = macro_f1(cm)
    majority = max(np.bincount(yte.numpy())) / len(yte)
    results = {"params": n_params, "best_val_acc": best_acc, "test_loss": test_loss, "test_acc": test_acc,
               "test_macro_f1": f1_macro, "f1_per_class": dict(zip(LABELS, f1_each)),
               "majority_baseline_acc": float(majority), "confusion_matrix": cm.tolist(), "labels": LABELS}
    print(f"\nTEST accuracy {test_acc:.3f} | macro-F1 {f1_macro:.3f} | majority baseline {majority:.3f}")
    print("Confusion matrix (rows = true, cols = predicted) ", LABELS)
    print(cm)

    # ---- qualitative sanity checks (>= 3 required by the handout)
    lines = ["Hand-written inputs:"]
    probes = [
        ("We fine-tune a pretrained language model for machine translation and report BLEU on WMT.", "NLP"),
        ("We propose a convolutional network for object detection and evaluate it on COCO images.", "CV"),
        ("We prove regret bounds for stochastic gradient descent in non-convex optimization.", "ML"),
    ]
    for text, expected in probes:
        label, probs = predict_text(model, tok, text, device, max_len)
        lines.append(f"  expected {expected:3s} | predicted {label:3s} | probs "
                     f"{[round(float(p), 2) for p in probs]} | {text}")
    lines.append("Random test-set abstracts:")
    for i in random.Random(0).sample(range(len(dte)), 3):
        label, probs = predict_text(model, tok, dte["abstract"][i], device, max_len)
        lines.append(f"  true {dte['label'][i]:3s} | predicted {label:3s} | confidence {float(probs.max()):.2f}"
                     f" | {dte['title'][i][:80]}")
    print("\n" + "\n".join(lines))

    (OUT / "encoder_sanity.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "encoder_history.json").write_text(json.dumps(history, indent=2))
    (OUT / "encoder_results.json").write_text(json.dumps(results, indent=2))

    # ---- loss curves
    ep = range(1, EPOCHS + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, history["train_loss"], label="train"); ax[0].plot(ep, history["val_loss"], label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("cross-entropy loss"); ax[0].set_title("Encoder-only: loss"); ax[0].legend()
    ax[1].plot(ep, history["val_acc"], color="tab:green")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation accuracy"); ax[1].set_title("Encoder-only: accuracy")
    fig.tight_layout(); fig.savefig(OUT / "encoder_loss.png", dpi=150)
    print(f"\nSaved curves and results to {OUT}")


if __name__ == "__main__":
    main()
