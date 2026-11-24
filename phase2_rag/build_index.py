"""Module 2c (1/2): embed every chunk and build the FAISS index.

Run from the repo root:   python -m phase2_rag.build_index
Reads   phase2_rag/corpus/chunks.jsonl           (Module 2b)
Writes  phase2_rag/index/faiss.index             (IndexFlatIP over L2-normalised vectors = cosine similarity)
        phase2_rag/index/chunks_meta.jsonl       (chunk records in index order: row i of the index = line i)
        phase2_rag/index/index_config.json       (model name, dimension, options; read back by the Retriever)

Each chunk is embedded together with a small header, "<paper title> | <Section>\\n<chunk text>", so the vector
knows which paper and section it belongs to (disable with --no-header for the ablation).
The index is exact (flat): with only a few thousand chunks, approximate search would add error and no speed.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def embed_text(chunk, header=True):
    return f"{chunk['title']} | {chunk['section']}\n{chunk['text']}" if header else chunk["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="chunks.jsonl", help="file inside phase2_rag/corpus/")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default="index", help="directory name inside phase2_rag/")
    ap.add_argument("--no-header", action="store_true", help="embed the chunk text only (ablation)")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    import faiss
    import torch
    from sentence_transformers import SentenceTransformer

    chunks = [json.loads(l) for l in open(CORPUS / args.chunks, encoding="utf-8")]
    texts = [embed_text(c, not args.no_header) for c in chunks]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)
    model.max_seq_length = 512
    print(f"{len(chunks)} chunks | model {args.model} | device {device} | header {not args.no_header}")

    t0 = time.time()
    emb = model.encode(texts, batch_size=args.batch, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True).astype("float32")
    print(f"embedded in {time.time() - t0:.0f}s -> matrix {emb.shape}, "
          f"max |norm-1| = {np.abs(np.linalg.norm(emb, axis=1) - 1).max():.1e}")

    index = faiss.IndexFlatIP(emb.shape[1])          # inner product of unit vectors = cosine similarity
    index.add(emb)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "faiss.index"))
    with open(out / "chunks_meta.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (out / "index_config.json").write_text(json.dumps({
        "model": args.model, "dim": int(emb.shape[1]), "n_chunks": len(chunks), "chunks_file": args.chunks,
        "header": not args.no_header, "query_prefix": True, "metric": "cosine (inner product, normalised)"}, indent=2))
    print(f"saved index with {index.ntotal} vectors to {out}")


if __name__ == "__main__":
    main()
