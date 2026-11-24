"""Module 2b: section-aware chunking with overlap and metadata.

Reads corpus/parsed/<paper_id>.json (Module 2a) and writes corpus/chunks.jsonl, one chunk per line:
    chunk_id   "<paper>_<Section>_<k>", e.g. "LoRA_Method_2"   (unique; used as ground truth in the benchmark)
    paper_id, title, year, section, heading, page, page_end, chunk_idx, n_words, text
    cite       "[LoRA, Method]"   (the [PaperID, Sec] citation shown in answers)

Rules
  * A chunk never crosses a section boundary (so "Method" questions can be answered from Method chunks only).
  * The Abstract is always exactly one chunk.
  * Sliding window of `size` words with `overlap` words of overlap. The end of a window is moved back to the
    nearest sentence end (last quarter of the window) and the next window starts at a sentence start inside
    the overlap, so chunks read cleanly. A tiny tail (< 20 words) is absorbed into the previous chunk.
  * Text is NFKC-normalised, so PDF ligatures (fi, fl, ffi) become plain letters.
  * "Tokens" are whitespace words; 200 words is roughly 270 word-pieces, safely inside the 512-token limit of
    the embedding model.

Run from the repo root:
    python -m phase2_rag.chunking                       # defaults: 200 words, 40 overlap
    python -m phase2_rag.chunking --size 120 --overlap 24 --out chunks_small.jsonl     # for the chunking ablation
"""
import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
PARSED = CORPUS / "parsed"

ABBREV = {"al.", "e.g.", "i.e.", "fig.", "figs.", "eq.", "eqs.", "vs.", "cf.", "etc.", "sec.", "tab.", "no.", "approx."}
MIN_SECTION_WORDS = 15      # shorter section fragments are dropped (page furniture, stray captions)
MIN_TAIL_WORDS = 20         # a final window adding fewer new words than this is merged into the previous one


def is_sentence_end(word):
    w = word.lower()
    if not w.endswith((".", "?", "!")) or w in ABBREV:
        return False
    return not re.fullmatch(r"\(?\d+\.", w) and not re.fullmatch(r"[a-z]\.", w)    # "3." and "A." are list markers


def split_windows(words, size, overlap, min_tail=MIN_TAIL_WORDS):
    """Return [(start, end), ...] word-index windows covering `words` (end exclusive)."""
    n, windows, i = len(words), [], 0
    while True:
        j = min(i + size, n)
        if j < n:                                              # snap the end back to a sentence boundary
            for k in range(j, i + int(0.75 * size), -1):
                if is_sentence_end(words[k - 1]):
                    j = k
                    break
        if n - j < min_tail:
            j = n
        windows.append((i, j))
        if j >= n:
            break
        start = j - overlap                                    # next window: begin at a sentence start in the overlap
        for k in range(max(start, i + 1), j):
            if is_sentence_end(words[k - 1]):
                start = k
                break
        i = max(start, i + 1)
    return windows


def segments(paragraphs):
    """Group consecutive paragraphs that share a section."""
    seg = None
    for p in paragraphs:
        if seg is None or p["section"] != seg["section"]:
            if seg:
                yield seg
            seg = {"section": p["section"], "paras": []}
        seg["paras"].append(p)
    if seg:
        yield seg


def chunk_paper(record, size=200, overlap=40):
    chunks, counters = [], defaultdict(int)
    for seg in segments(record["paragraphs"]):
        words, para_of = [], []
        for pi, p in enumerate(seg["paras"]):
            w = unicodedata.normalize("NFKC", p["text"]).split()     # "\ufb01ne-tune" -> "fine-tune"
            words.extend(w)
            para_of.extend([pi] * len(w))
        section = seg["section"]
        if section == "Abstract":
            windows = [(0, len(words))]                        # the abstract is always a single chunk
        elif len(words) < MIN_SECTION_WORDS:
            continue
        else:
            windows = split_windows(words, size, overlap)
        for a, b in windows:
            first, last = seg["paras"][para_of[a]], seg["paras"][para_of[b - 1]]
            k = counters[section]
            counters[section] += 1
            chunks.append({
                "chunk_id": f"{record['paper_id']}_{section}_{k}",
                "paper_id": record["paper_id"], "title": record["title"], "year": record["year"],
                "section": section, "heading": first["heading"], "page": first["page"], "page_end": last["page"],
                "chunk_idx": k, "n_words": b - a, "text": " ".join(words[a:b]),
                "cite": f"[{record['paper_id']}, {section}]",
            })
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=200, help="window size in words")
    ap.add_argument("--overlap", type=int, default=40, help="overlap in words")
    ap.add_argument("--out", default="chunks.jsonl", help="file name inside phase2_rag/corpus/")
    args = ap.parse_args()

    all_chunks = []
    for path in sorted(PARSED.glob("*.json")):
        all_chunks.extend(chunk_paper(json.loads(path.read_text(encoding="utf-8")), args.size, args.overlap))
    ids = [c["chunk_id"] for c in all_chunks]
    assert len(ids) == len(set(ids)), "chunk ids must be unique"
    out = CORPUS / args.out
    with open(out, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    words = [c["n_words"] for c in all_chunks]
    by_sec = Counter(c["section"] for c in all_chunks)
    print(f"{len(all_chunks)} chunks from {len({c['paper_id'] for c in all_chunks})} papers "
          f"(size {args.size}, overlap {args.overlap}) -> {out}")
    print(f"words per chunk: mean {sum(words) / len(words):.0f}, min {min(words)}, max {max(words)}")
    print("chunks per section:", dict(by_sec))
    per_paper = Counter(c["paper_id"] for c in all_chunks)
    print("fewest / most chunks per paper:", per_paper.most_common()[-3:], per_paper.most_common(3))


if __name__ == "__main__":
    main()
