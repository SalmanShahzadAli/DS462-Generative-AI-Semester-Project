"""Train and evaluate the encoder-decoder (T5/BART-style) abstract -> TL;DR model.

Run from the repo root:
    python -m phase1_transformers.train_seq2seq                       # v1: SciTLDR only, original settings
    python -m phase1_transformers.train_seq2seq --data aug --tag v2 --epochs 60 --lr 1e-3 --dropout 0.1
Outputs (phase1_transformers/outputs/), with <tag> = v1 by default:
    seq2seq_<tag>_best.pt, _history.json, _loss.png, _results.json, _sanity.txt
"""
import argparse
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from rouge_score import rouge_scorer

from phase1_transformers.models import Seq2SeqTransformer
from phase1_transformers.tokenizer import SimpleTokenizer, pad_batch

ROOT = Path(__file__).resolve().parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
SRC_LEN, TGT_LEN = 256, 48
EPOCHS, BATCH, LR, WARMUP, WEIGHT_DECAY, DROPOUT, SEED = 25, 32, 5e-4, 150, 0.01, 0.3, 42


def make_pairs(df, split, tok):
    d = df[df["split"] == split].reset_index(drop=True)
    src = [tok.encode(s, max_len=SRC_LEN) for s in d["source"]]
    # <bos> w1 .. wn <eos>  (at most TGT_LEN + 1 ids); decoder input = [:-1], target = [1:]
    tgt = [tok.encode(t, max_len=TGT_LEN + 1, add_bos=True, add_eos=True) for t in d["target"]]
    return src, tgt, d


def s2s_batches(src, tgt, bs, pad_id, shuffle):
    idx = list(range(len(src)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        s = pad_batch([src[j] for j in b], pad_id)
        t = pad_batch([tgt[j] for j in b], pad_id)
        yield s, t[:, :-1], t[:, 1:]


def token_loss(model, s, t_in, t_out, pad_id):
    logits = model(s, t_in)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), t_out.reshape(-1),
                           ignore_index=pad_id, reduction="sum")
    return loss, int((t_out != pad_id).sum())


@torch.no_grad()
def evaluate(model, src, tgt, device, pad_id, mismatch=False):
    """mismatch=True pairs every target with ANOTHER example's source (diagnostic: does the model use the source?)."""
    model.eval()
    if mismatch:
        src = src[1:] + src[:1]
    total, count = 0.0, 0
    for s, t_in, t_out in s2s_batches(src, tgt, 64, pad_id, False):
        loss, n = token_loss(model, s.to(device), t_in.to(device), t_out.to(device), pad_id)
        total += loss.item(); count += n
    return total / count


def summarize(model, tok, src_ids, device, bs=32):
    banned = (tok.pad_id, tok.bos_id, tok.unk_id, tok.cls_id)
    outs = []
    for i in range(0, len(src_ids), bs):
        s = pad_batch(src_ids[i:i + bs], tok.pad_id).to(device)
        ys = model.generate(s, tok.bos_id, tok.eos_id, max_new_tokens=TGT_LEN, banned_ids=banned)
        for row in ys.tolist():
            row = row[1:]                                    # drop <bos>
            if tok.eos_id in row:
                row = row[:row.index(tok.eos_id)]
            outs.append(tok.decode(row))
    return outs


def mean_rouge(preds, refs):
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    tot = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for p, r in zip(preds, refs):
        s = sc.score(r, p)
        for k in tot:
            tot[k] += s[k].fmeasure
    return {k: v / len(refs) for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["base", "aug"], default="base")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--dropout", type=float, default=DROPOUT)
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()
    epochs, lr, dropout, batch = args.epochs, args.lr, args.dropout, args.batch
    suffix = "_aug" if args.data == "aug" else ""
    prefix = "tldr : " if args.data == "aug" else ""      # task prefix used by the augmented data
    name = f"seq2seq_{args.tag}"

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = {"d_model": 128, "n_layers": 2, "n_heads": 4}
    cfg_path = ROOT.parent / "config.yaml"
    if cfg_path.exists():
        cfg.update({k: v for k, v in yaml.safe_load(cfg_path.read_text()).get("phase1", {}).items() if k in cfg})

    tok = SimpleTokenizer.load(DATA / f"tldr{suffix}_tokenizer.json")
    df = pd.read_csv(DATA / f"tldr{suffix}.csv")
    source_name = (DATA / f"tldr{suffix}_source.txt").read_text()
    tr_s, tr_t, _ = make_pairs(df, "train", tok)
    va_s, va_t, _ = make_pairs(df, "val", tok)
    te_s, te_t, dte = make_pairs(df, "test", tok)

    model = Seq2SeqTransformer(len(tok), cfg["d_model"], cfg["n_layers"], cfg["n_heads"],
                               d_ff=4 * cfg["d_model"], src_max_len=SRC_LEN, tgt_max_len=TGT_LEN + 16,
                               dropout=dropout, pad_id=tok.pad_id).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"data: {source_name} | device={device} | train/val/test = {len(tr_s)}/{len(va_s)}/{len(te_s)} "
          f"| params = {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    total_steps = epochs * ((len(tr_s) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / WARMUP, max(0.1, 1 - s / total_steps)))

    history = {"train_loss": [], "val_loss": []}
    best = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for s, t_in, t_out in s2s_batches(tr_s, tr_t, batch, tok.pad_id, True):
            loss, n = token_loss(model, s.to(device), t_in.to(device), t_out.to(device), tok.pad_id)
            opt.zero_grad()
            (loss / n).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            total += loss.item(); count += n
        val_loss = evaluate(model, va_s, va_t, device, tok.pad_id)
        history["train_loss"].append(total / count); history["val_loss"].append(val_loss)
        print(f"epoch {epoch:2d} | train loss {total / count:.4f} | val loss {val_loss:.4f} "
              f"| val perplexity {math.exp(val_loss):.1f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "cfg": cfg, "vocab_size": len(tok)}, OUT / f"{name}_best.pt")

    model.load_state_dict(torch.load(OUT / f"{name}_best.pt", map_location=device)["model"])
    gap_a = evaluate(model, va_s, va_t, device, tok.pad_id)
    gap_b = evaluate(model, va_s, va_t, device, tok.pad_id, mismatch=True)
    print(f"\nSource-use check (val loss): correct source {gap_a:.4f} | mismatched source {gap_b:.4f} "
          f"| gap {gap_b - gap_a:+.4f}  (gap near 0 = the decoder ignores the source)")
    preds = summarize(model, tok, te_s, device)
    refs = list(dte["target"])
    rouge = mean_rouge(preds, refs)
    # trivial extractive baseline: the first N words of the abstract, N = mean reference length
    n_lead = int(round(np.mean([len(r.split()) for r in refs])))
    lead = [" ".join(s[len(prefix):].split()[:n_lead]) if s.startswith(prefix) else " ".join(s.split()[:n_lead])
            for s in dte["source"]]
    rouge_lead = mean_rouge(lead, refs)
    print(f"\nTEST ROUGE (F1)  model: R1 {rouge['rouge1']:.3f} R2 {rouge['rouge2']:.3f} RL {rouge['rougeL']:.3f}")
    print(f"                 lead-{n_lead} baseline: R1 {rouge_lead['rouge1']:.3f} "
          f"R2 {rouge_lead['rouge2']:.3f} RL {rouge_lead['rougeL']:.3f}")

    # ---- qualitative sanity checks (>= 3 required by the handout)
    lines = [f"Data source: {source_name}", "Test-set examples:"]
    for i in random.Random(0).sample(range(len(dte)), 3):
        lines.append(f"  SOURCE: {dte['source'][i][len(prefix):][:220]}...\n  REFERENCE: {refs[i]}\n  MODEL: {preds[i]}\n")
    custom = ("Low-rank adaptation freezes the pretrained model weights and injects trainable rank "
              "decomposition matrices into each layer of the Transformer, greatly reducing the number "
              "of trainable parameters for downstream tasks while matching the quality of full fine-tuning.")
    lines.append("Hand-written abstract:")
    lines.append(f"  SOURCE: {custom}\n  MODEL: {summarize(model, tok, [tok.encode(prefix + custom, max_len=SRC_LEN)], device)[0]}")
    print("\n" + "\n".join(lines))

    results = {"tag": args.tag, "data_source": source_name, "epochs": epochs, "lr": lr, "dropout": dropout,
               "params": n_params, "best_val_loss": best, "best_val_perplexity": math.exp(best),
               "val_loss_correct_source": gap_a, "val_loss_mismatched_source": gap_b, "test_rouge": rouge,
               f"lead_{n_lead}_baseline_rouge": rouge_lead}
    (OUT / f"{name}_sanity.txt").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"{name}_history.json").write_text(json.dumps(history, indent=2))
    (OUT / f"{name}_results.json").write_text(json.dumps(results, indent=2))

    ep = range(1, epochs + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(ep, history["train_loss"], label="train"); ax.plot(ep, history["val_loss"], label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("target-token cross-entropy"); ax.set_title(f"Encoder-decoder ({args.tag}): loss"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / f"{name}_loss.png", dpi=150)
    print(f"\nSaved curves and results to {OUT}")


if __name__ == "__main__":
    main()
