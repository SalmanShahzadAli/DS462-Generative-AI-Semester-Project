"""Train and evaluate the decoder-only (GPT-style) causal language model on arXiv abstracts.

Run from the repo root:   python -m phase1_transformers.train_decoder
Outputs (phase1_transformers/outputs/): decoder_best.pt, decoder_history.json,
decoder_loss.png, decoder_results.json, decoder_sanity.txt
"""
import json
import math
import random
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from phase1_transformers.models import DecoderLM
from phase1_transformers.tokenizer import SimpleTokenizer, pad_batch

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
EPOCHS, BATCH, LR, WARMUP, WEIGHT_DECAY, DROPOUT, SEED = 12, 64, 1e-3, 100, 0.01, 0.2, 42


def make_sequences(df, split, tok, max_len):
    """<bos> w1 ... wn [<eos>], at most max_len + 1 ids. <eos> is added only if the abstract was
    not truncated, so the model never learns to stop in the middle of a sentence."""
    seqs = []
    for text in df[df["split"] == split]["abstract"]:
        ids = tok.encode(text, max_len=max_len + 1, add_bos=True)
        if len(ids) < max_len + 1:
            ids.append(tok.eos_id)
        seqs.append(ids)
    return seqs


def lm_batches(seqs, bs, pad_id, shuffle):
    idx = list(range(len(seqs)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        batch = pad_batch([seqs[j] for j in idx[i:i + bs]], pad_id)   # (B, L)
        yield batch[:, :-1], batch[:, 1:]                              # inputs, next-token targets


def token_loss(model, x, y, pad_id):
    """Summed cross-entropy over non-pad targets, and the number of such targets."""
    logits = model(x)                                                  # (B, T, V)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                           ignore_index=pad_id, reduction="sum")
    return loss, int((y != pad_id).sum())


@torch.no_grad()
def evaluate(model, seqs, device, pad_id):
    model.eval()
    total, count = 0.0, 0
    for x, y in lm_batches(seqs, 128, pad_id, False):
        loss, n = token_loss(model, x.to(device), y.to(device), pad_id)
        total += loss.item(); count += n
    return total / count


def unigram_perplexity(train_seqs, eval_seqs, vocab_size):
    """Baseline that ignores context: add-one-smoothed unigram model."""
    counts = Counter(t for s in train_seqs for t in s[1:])
    total = sum(counts.values())
    nll, n = 0.0, 0
    for s in eval_seqs:
        for t in s[1:]:
            nll -= math.log((counts[t] + 1) / (total + vocab_size)); n += 1
    return math.exp(nll / n)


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
    tr, va, te = (make_sequences(df, s, tok, max_len) for s in ("train", "val", "test"))

    model = DecoderLM(len(tok), cfg["d_model"], cfg["n_layers"], cfg["n_heads"], d_ff=4 * cfg["d_model"],
                      max_len=max_len, dropout=DROPOUT, pad_id=tok.pad_id).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device} | train/val/test docs = {len(tr)}/{len(va)}/{len(te)} | params = {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    total_steps = EPOCHS * ((len(tr) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / WARMUP, max(0.1, 1 - s / total_steps)))

    history = {"train_loss": [], "val_loss": []}
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in lm_batches(tr, BATCH, tok.pad_id, True):
            loss, n = token_loss(model, x.to(device), y.to(device), tok.pad_id)
            opt.zero_grad()
            (loss / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item(); count += n
        val_loss = evaluate(model, va, device, tok.pad_id)
        history["train_loss"].append(total / count); history["val_loss"].append(val_loss)
        print(f"epoch {epoch:2d} | train loss {total / count:.4f} | val loss {val_loss:.4f} "
              f"| val perplexity {math.exp(val_loss):.1f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "cfg": cfg, "vocab_size": len(tok),
                        "dropout": DROPOUT}, OUT / "decoder_best.pt")

    model.load_state_dict(torch.load(OUT / "decoder_best.pt", map_location=device)["model"])
    test_loss = evaluate(model, te, device, tok.pad_id)
    uni_test = unigram_perplexity(tr, te, len(tok))
    print(f"\nTEST loss {test_loss:.4f} | perplexity {math.exp(test_loss):.1f} "
          f"| unigram baseline perplexity {uni_test:.1f}")

    # ---- qualitative sanity checks (>= 3 required by the handout)
    banned = (tok.pad_id, tok.bos_id, tok.unk_id, tok.cls_id)
    lines = ["Generated continuations (temperature 0.8, top-k 20):"]
    torch.manual_seed(1)
    for prompt in ["We propose a novel", "In this paper, we study", "Large language models"]:
        ids = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        out = model.generate(ids, max_new_tokens=40, eos_id=tok.eos_id, banned_ids=banned)
        lines.append(f"  prompt: {prompt!r}\n    -> {tok.decode(out[0].tolist())}")
    lines.append("Top-5 next-token predictions:")
    for prompt in ["the proposed method outperforms", "we train a deep neural"]:
        ids = torch.tensor([tok.encode(prompt, add_bos=True)], device=device)
        probs = model.next_token_probs(ids)
        top = torch.topk(probs, 5)
        lines.append(f"  {prompt!r} -> " + ", ".join(
            f"{tok.itos[i]} ({p:.2f})" for p, i in zip(top.values.tolist(), top.indices.tolist())))
    print("\n" + "\n".join(lines))

    results = {"params": n_params, "best_val_loss": best, "best_val_perplexity": math.exp(best),
               "test_loss": test_loss, "test_perplexity": math.exp(test_loss),
               "unigram_test_perplexity": uni_test}
    (OUT / "decoder_sanity.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / "decoder_history.json").write_text(json.dumps(history, indent=2))
    (OUT / "decoder_results.json").write_text(json.dumps(results, indent=2))

    ep = range(1, EPOCHS + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, history["train_loss"], label="train"); ax[0].plot(ep, history["val_loss"], label="validation")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("next-token cross-entropy"); ax[0].set_title("Decoder-only: loss"); ax[0].legend()
    ax[1].plot(ep, [math.exp(v) for v in history["val_loss"]], color="tab:green", label="validation")
    ax[1].axhline(uni_test, color="gray", linestyle="--", label="unigram baseline")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("perplexity"); ax[1].set_title("Decoder-only: perplexity"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "decoder_loss.png", dpi=150)
    print(f"\nSaved curves and results to {OUT}")


if __name__ == "__main__":
    main()
