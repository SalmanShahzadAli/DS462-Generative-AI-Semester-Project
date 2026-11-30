"""Module 3b: QLoRA fine-tuning of Qwen2.5-1.5B-Instruct on the RAG instruction dataset.

Run from the repo root on a T4 GPU (Runtime > Change runtime type > T4):
    !python -m phase3_peft.train_qlora --name qlora_v1                  # r=16, alpha=32, 3 epochs
    !python -m phase3_peft.train_qlora --name smoke --max-steps 3 --limit 16        # 2-minute smoke test
    !python -m phase3_peft.train_qlora --name qlora_r8 --r 8 --alpha 16             # hyper-parameter ablation
    !python -m phase3_peft.train_qlora --name qlora_v2 --train-file train_aug.jsonl --epochs 2    # v2: + unnamed questions
    !python -m phase3_peft.train_qlora --name qlora_v1 --ckpt-dir /content/drive/MyDrive/DS462_backup/ckpt_v1 \\
            --adapter-dir /content/drive/MyDrive/DS462_backup/adapters/qlora_v1      # survives a runtime reset
Writes  phase3_peft/adapters/<name>/            LoRA adapter (+ tokenizer)
        phase3_peft/outputs/<name>_config.json  r, alpha, target modules, trainable parameters, hyper-parameters, losses
        phase3_peft/outputs/<name>_loss.png     training and validation loss curves

How an example becomes a training sequence
    prompt     chat template(system rules + retrieved passages + question) + the assistant header
    completion cited answer or "Insufficient evidence" + <|im_end|>
    labels     -100 (ignored) for every prompt token, the real ids for the completion  =>  the loss is computed ONLY on
               what the model should generate, never on the long retrieved context.
QLoRA = the frozen base model is stored in 4-bit NF4 (double quantisation); only the small LoRA matrices A, B
(W' = W + (alpha / r) * B A) are trained in higher precision.
"""
import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA, ADAPTERS, OUT = ROOT / "data", ROOT / "adapters", ROOT / "outputs"
MODULES_ALL = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MODULES_ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def tokenize_example(ex, tok, max_len=2304):
    """-> {"input_ids", "labels"} with the prompt masked out of the loss, or None if the example is too long."""
    prompt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tok(ex["completion"][0]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(completion_ids) > max_len:
        return None
    return {"input_ids": prompt_ids + completion_ids, "labels": [-100] * len(prompt_ids) + completion_ids}


def featurize(examples, tok, max_len):
    feats = [tokenize_example(e, tok, max_len) for e in examples]
    kept = [f for f in feats if f is not None]
    if len(kept) < len(feats):
        print(f"  skipped {len(feats) - len(kept)} examples longer than {max_len} tokens")
    return kept


class Collator:
    """Right-pads a batch; padded positions get attention 0 and label -100."""

    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        import torch

        n, longest = len(feats), max(len(f["input_ids"]) for f in feats)
        ids = torch.full((n, longest), self.pad_id, dtype=torch.long)
        labels = torch.full((n, longest), -100, dtype=torch.long)
        mask = torch.zeros((n, longest), dtype=torch.long)
        for i, f in enumerate(feats):
            k = len(f["input_ids"])
            ids[i, :k] = torch.tensor(f["input_ids"])
            labels[i, :k] = torch.tensor(f["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


class ListDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def make_training_args(TrainingArguments, kwargs):
    """Build TrainingArguments across transformers versions: argument names that this version does not know
    (renamed or removed between releases) are adapted or dropped with a printed notice instead of crashing."""
    import dataclasses

    fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    kwargs = dict(kwargs)
    kwargs["eval_strategy" if "eval_strategy" in fields else "evaluation_strategy"] = "epoch"
    for name in [k for k in kwargs if k not in fields]:
        print(f"  note: this transformers version has no TrainingArguments.{name} - ignored")
        del kwargs[name]
    return TrainingArguments(**kwargs)


def plot_losses(history, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tr = [(h["step"], h["loss"]) for h in history if "loss" in h]
    ev = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    if tr:
        ax.plot(*zip(*tr), label="train")
    if ev:
        ax.plot(*zip(*ev), "o-", label="validation")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("loss (completion tokens only)"); ax.set_title(title); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="qlora_v1")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--targets", choices=["all", "attn"], default="all", help="all linear layers, or attention projections only")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2304)
    ap.add_argument("--limit", type=int, help="use only the first N training examples (smoke test)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-file", default="train.jsonl", help="file in phase3_peft/data (e.g. train_aug.jsonl)")
    ap.add_argument("--ckpt-dir", help="where per-epoch checkpoints go (use a Google Drive path to survive runtime resets)")
    ap.add_argument("--adapter-dir", help="where the final adapter goes (default phase3_peft/adapters/<name>)")
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainingArguments,
                              set_seed)

    import peft
    import transformers
    assert torch.cuda.is_available(), "QLoRA needs a GPU: Runtime > Change runtime type > T4 GPU"
    print(f"transformers {transformers.__version__} | peft {peft.__version__} | torch {torch.__version__} | {torch.cuda.get_device_name(0)}")
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    train_rows = read_jsonl(DATA / args.train_file)[: args.limit]
    val_path = DATA / "val.jsonl" if (DATA / "val.jsonl").exists() else DATA / "val_draft.jsonl"
    if val_path.name != "val.jsonl":
        print("WARNING: val.jsonl (the manually verified split) not found - using the UNVERIFIED val_draft.jsonl")
    val_rows = read_jsonl(val_path)[: args.limit]
    train_feats, val_feats = featurize(train_rows, tok, args.max_len), featurize(val_rows, tok, args.max_len)
    lengths = [len(f["input_ids"]) for f in train_feats]
    print(f"train {len(train_feats)} | val {len(val_feats)} ({val_path.name}) | sequence length mean {sum(lengths) / len(lengths):.0f}, max {max(lengths)}")

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map={"": 0}, dtype=torch.float16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout, bias="none", task_type="CAUSAL_LM",
                      target_modules=MODULES_ALL if args.targets == "all" else MODULES_ATTN)
    model = get_peft_model(model, lora)
    try:
        trainable, total = model.get_nb_trainable_parameters()
    except AttributeError:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
    print(f"LoRA r={args.r} alpha={args.alpha} targets={lora.target_modules}\ntrainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")
    model.config.use_cache = False

    steps_per_epoch = max(1, -(-len(train_feats) // (args.batch * args.accum)))
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    kwargs = dict(output_dir=args.ckpt_dir or str(OUT / f"{args.name}_trainer"), per_device_train_batch_size=args.batch,
                  per_device_eval_batch_size=1, gradient_accumulation_steps=args.accum, num_train_epochs=args.epochs,
                  max_steps=args.max_steps, learning_rate=args.lr, lr_scheduler_type="cosine",
                  warmup_steps=max(1, round(0.05 * total_steps)), weight_decay=0.0, fp16=True, gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant": False}, optim="paged_adamw_8bit",
                  logging_steps=5, save_strategy="epoch", save_total_limit=1, save_only_model=True,
                  report_to="none", remove_unused_columns=False, seed=args.seed)
    targs = make_training_args(TrainingArguments, kwargs)
    trainer = Trainer(model=model, args=targs, train_dataset=ListDataset(train_feats), eval_dataset=ListDataset(val_feats),
                      data_collator=Collator(tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    adapter_dir = Path(args.adapter_dir) if args.adapter_dir else ADAPTERS / args.name
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_dir)
    tok.save_pretrained(adapter_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    hist = trainer.state.log_history
    plot_losses(hist, OUT / f"{args.name}_loss.png", f"QLoRA r={args.r}, alpha={args.alpha}")
    config = {"name": args.name, "base_model": args.model, "quantization": "4-bit NF4, double quant, fp16 compute",
              "lora_r": args.r, "lora_alpha": args.alpha, "lora_dropout": args.dropout, "target_modules": sorted(lora.target_modules),
              "trainable_parameters": trainable, "total_parameters": total, "trainable_percent": 100 * trainable / total,
              "epochs": args.epochs, "learning_rate": args.lr, "batch_size": args.batch, "grad_accumulation": args.accum,
              "effective_batch_size": args.batch * args.accum, "max_len": args.max_len, "optimizer": "paged_adamw_8bit",
              "scheduler": "cosine, 5% warmup", "n_train": len(train_feats), "n_val": len(val_feats), "train_file": args.train_file, "val_file": val_path.name,
              "train_minutes": round(minutes, 1), "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
              "final_train_loss": next((h["loss"] for h in reversed(hist) if "loss" in h), None),
              "eval_losses": [h["eval_loss"] for h in hist if "eval_loss" in h], "log_history": hist}
    (OUT / f"{args.name}_config.json").write_text(json.dumps(config, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o)))
    print(f"\nsaved adapter to {adapter_dir}\ntrain {minutes:.1f} min | peak GPU {config['peak_gpu_gb']} GB | "
          f"eval losses {[round(x, 3) for x in config['eval_losses']]}")


if __name__ == "__main__":
    main()
