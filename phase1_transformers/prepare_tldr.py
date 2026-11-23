"""Module 1d data: abstract -> one-line TL;DR pairs for the encoder-decoder model.

Primary source : SciTLDR ("Abstract" config, Cachola et al. 2020), loaded through Hugging Face.
Fallback       : abstract -> paper title, built from the arXiv abstracts of Module 1b
                 (used only if SciTLDR cannot be loaded; the chosen source is printed and saved).

Run from the repo root:
    python -m phase1_transformers.prepare_tldr                # SciTLDR only          -> data/tldr*.{csv,json,txt}
    python -m phase1_transformers.prepare_tldr --with_titles  # + arXiv title pairs   -> data/tldr_aug*.{csv,json,txt}

--with_titles adds abstract -> title pairs from the TRAIN split of our arXiv corpus as extra training data.
Task prefixes tell the model which output style is wanted ("tldr :" or "title :"). Validation and test stay
pure SciTLDR, and any arXiv abstract that also appears in SciTLDR val/test is dropped (leakage guard).
Train keeps every reference TL;DR as its own pair; val/test keep the first reference only.
"""
import re
import sys
from pathlib import Path

import pandas as pd

from phase1_transformers.tokenizer import SimpleTokenizer, basic_tokenize

DATA = Path(__file__).resolve().parent / "data"
HF_PARQUET = "hf://datasets/allenai/scitldr@refs%2Fconvert%2Fparquet/Abstract/"


def load_scitldr():
    """Try several loading routes (library versions differ); return {split: iterable of rows} or None."""
    try:
        from datasets import load_dataset
        for kwargs in (dict(name="Abstract"),
                       dict(name="Abstract", revision="refs/convert/parquet"),
                       dict(name="Abstract", trust_remote_code=True)):
            try:
                ds = load_dataset("allenai/scitldr", **kwargs)
                return {k: ds[k] for k in ("train", "validation", "test")}
            except Exception as e:
                print(f"  load_dataset{kwargs} failed: {str(e)[:120]}")
    except ImportError:
        print("  `datasets` is not installed")
    try:
        return {k: pd.read_parquet(f"{HF_PARQUET}{k}/0000.parquet").to_dict("records")
                for k in ("train", "validation", "test")}
    except Exception as e:
        print(f"  parquet route failed: {str(e)[:120]}")
    return None


def pairs_from_scitldr(splits):
    out = []
    for hf_split, ours in (("train", "train"), ("validation", "val"), ("test", "test")):
        for row in splits[hf_split]:
            src = " ".join(str(s) for s in list(row["source"])).strip()
            targets = [str(t).strip() for t in list(row["target"]) if str(t).strip()]
            if not src or not targets:
                continue
            for t in (targets if ours == "train" else targets[:1]):
                out.append({"split": ours, "source": src, "target": t})
    return out


def pairs_from_titles():
    df = pd.read_csv(DATA / "abstracts.csv")
    return [{"split": r.split, "source": r.abstract, "target": r.title} for r in df.itertuples()]


def norm(text):
    """Key for duplicate detection: first 100 alphanumeric characters, lower-cased."""
    return re.sub(r"[^a-z0-9]", "", text.lower())[:100]


def augment_with_titles(rows, abstracts_df):
    """Prefix SciTLDR sources with 'tldr :' and add leak-free 'title :' pairs from our arXiv train split."""
    held_out = {norm(r["source"]) for r in rows if r["split"] in ("val", "test")}
    out = [{**r, "source": "tldr : " + r["source"]} for r in rows]
    added = dropped = 0
    for r in abstracts_df[abstracts_df["split"] == "train"].itertuples():
        if norm(r.abstract) in held_out:
            dropped += 1
            continue
        out.append({"split": "train", "source": "title : " + r.abstract, "target": r.title})
        added += 1
    print(f"Added {added} abstract->title training pairs ({dropped} dropped as SciTLDR val/test duplicates)")
    return out


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    with_titles = "--with_titles" in sys.argv
    suffix = "_aug" if with_titles else ""
    print("Loading SciTLDR ...")
    splits = load_scitldr()
    if splits is not None:
        rows, source = pairs_from_scitldr(splits), "SciTLDR (Abstract config)"
        if with_titles:
            rows = augment_with_titles(rows, pd.read_csv(DATA / "abstracts.csv"))
            source += " + arXiv title pairs"
    else:
        print("SciTLDR unavailable -> falling back to abstract -> title pairs")
        rows, source = pairs_from_titles(), "arXiv abstract -> title (fallback)"
    df = pd.DataFrame(rows)
    df.to_csv(DATA / f"tldr{suffix}.csv", index=False)
    (DATA / f"tldr{suffix}_source.txt").write_text(source)

    train = df[df["split"] == "train"]
    tok = SimpleTokenizer.build(list(train["source"]) + list(train["target"]), max_size=8000, min_freq=2)
    tok.save(DATA / f"tldr{suffix}_tokenizer.json")

    src_len = df["source"].map(lambda s: len(basic_tokenize(s)))
    tgt_len = df["target"].map(lambda s: len(basic_tokenize(s)))
    print(f"\nSource: {source}")
    print("Pairs per split:", df["split"].value_counts().to_dict())
    print(f"Vocab {len(tok)} | source mean {src_len.mean():.0f} tokens ({100 * (src_len > 256).mean():.0f}% > 256)"
          f" | target mean {tgt_len.mean():.0f} tokens ({100 * (tgt_len > 47).mean():.0f}% > 47)")
    ex = df[df["split"] == "val"].iloc[0]
    print(f"\nExample target: {ex['target']}\nExample source: {ex['source'][:300]}...")


if __name__ == "__main__":
    main()
