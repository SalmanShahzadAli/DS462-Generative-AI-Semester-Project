"""Module 2c (2/2): top-k retrieval with optional section awareness.

    r = Retriever.load()                                     # model + FAISS index from phase2_rag/index/
    hits = r.search("What rank did LoRA use?", k=5)          # flat dense retrieval
    hits = r.search(q, k=5, sections=["Method"], strict=True)   # hard section filter
    hits = r.search(q, k=5, sections=infer_sections(q))      # soft section prior (score boost)

Every hit is the chunk record plus  score  (raw cosine similarity) and  adj_score  (after the section boost).
The raw score of the best hit is what the "Insufficient evidence" fallback of Module 2d thresholds.

CLI (run from the repo root):
    python -m phase2_rag.retriever "How does QLoRA reduce memory?" --k 5 --auto
    python -m phase2_rag.retriever --demo        # in-scope vs out-of-scope top-1 scores, to calibrate the threshold
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
INDEX_DIR = ROOT / "index"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "     # recommended for BGE retrieval queries

# Question cues -> sections where the answer is most likely to live (used as a soft prior, never as a hard rule).
SECTION_CUES = [
    (r"\b(limitation|drawback|weakness|shortcoming|fail\w*|future work|downside)", ["Discussion", "Conclusion"]),
    (r"\b(baseline|compar\w+|result|accuracy|perform\w*|benchmark|outperform\w*|score|experiment\w*|evaluat\w+|"
     r"ablation|improv\w+)", ["Results"]),
    (r"\b(method|approach|architecture|algorithm|technique|objective|loss|train(?:ing|ed)?|rank|hyperparameter\w*|"
     r"implement\w*|propos\w+|how (?:does|do|is|are|did))", ["Method"]),
    (r"\b(related work|prior work|previous work|existing (?:work|methods?)|background)", ["Background"]),
    (r"\b(contribution\w*|main idea|summar\w+|overview|abstract|motivat\w+|what is)", ["Abstract", "Introduction"]),
]


def squash(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def build_aliases(rows):
    """Names a user may use for a paper. rows: dicts with paper_id, title, authors ("First A; Second B").
    -> (alias -> {paper_id}, first-author surname -> {paper_id}). Aliases are the paper id and the part of the
    title before a colon ("LoRA: Low-Rank ..." -> "lora"), compared with hyphens/spaces removed."""
    aliases, surnames = defaultdict(set), defaultdict(set)
    for r in rows:
        pid = r["paper_id"]
        aliases[squash(pid)].add(pid)
        if ":" in r["title"] and len(squash(r["title"].split(":")[0])) >= 3:
            aliases[squash(r["title"].split(":")[0])].add(pid)
        first = (r.get("authors") or "").split(";")[0].strip()
        if first:
            surnames[first.split()[-1].lower()].add(pid)
    return aliases, surnames


def infer_papers(query, aliases, surnames):
    """Papers explicitly named in the question: "Self-RAG", "LoRA", "Lewis et al.", "Dense Passage Retrieval"..."""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-\.]*", query)
    found = set()
    for n in range(1, 6):
        for i in range(len(tokens) - n + 1):
            found |= aliases.get(squash("".join(tokens[i:i + n])), set())
    for m in re.finditer(r"\b([A-Z][A-Za-z\-']+)\s+et\s+al", query):
        found |= surnames.get(m.group(1).lower(), set())
    return found


def infer_sections(query):
    """Rule-based guess of the sections a question should be answered from (ordered, no duplicates)."""
    q, out = query.lower(), []
    for pattern, sections in SECTION_CUES:
        if re.search(pattern, q):
            out.extend(s for s in sections if s not in out)
    return out


class Retriever:
    def __init__(self, index, meta, embed_fn, use_prefix=True, papers_rows=()):
        """index: anything with .search(x, k) -> (scores, ids)  (FAISS IndexFlatIP);  meta: chunk records in index
        order;  embed_fn: list[str] -> float32 array (n, dim), L2-normalised."""
        self.index, self.meta, self.embed, self.use_prefix = index, meta, embed_fn, use_prefix
        self.by_id = {c["chunk_id"]: c for c in meta}
        self.aliases, self.surnames = build_aliases(papers_rows)

    def papers_named_in(self, query):
        return infer_papers(query, self.aliases, self.surnames)

    @classmethod
    def load(cls, index_dir=INDEX_DIR, device=None):
        import faiss
        from sentence_transformers import SentenceTransformer

        index_dir = Path(index_dir)
        cfg = json.loads((index_dir / "index_config.json").read_text())
        index = faiss.read_index(str(index_dir / "faiss.index"))
        meta = [json.loads(l) for l in open(index_dir / "chunks_meta.jsonl", encoding="utf-8")]
        model = SentenceTransformer(cfg["model"], device=device)
        embed = lambda texts: model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        csv_path = ROOT / "corpus" / "papers.csv"
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8"))) if csv_path.exists() else []
        return cls(index, meta, embed, cfg.get("query_prefix", True), rows)

    def embed_query(self, query):
        return self.embed([(QUERY_PREFIX if self.use_prefix else "") + query])

    def search(self, query, k=5, sections=None, strict=False, boost=0.05, papers=None,
               paper_hint=None, paper_boost=0.05, exclude=("Appendix",)):
        """Top-k chunks.
        sections    preferred sections: their score gets +boost (soft prior), or everything else is dropped if strict
        paper_hint  papers named in the question: their chunks get +paper_boost (soft prior)
        papers      hard restriction to these paper_ids
        exclude     sections never returned (default: Appendix, which is mostly sample outputs and tables)
        The index is flat, so all chunks are scored exactly. score = raw cosine; adj_score = after the boosts."""
        scores, ids = self.index.search(self.embed_query(query), len(self.meta))
        hits = []
        for s, i in zip(scores[0], ids[0]):
            if i < 0:
                continue
            c = self.meta[i]
            if c["section"] in exclude or (papers and c["paper_id"] not in papers):
                continue
            in_sec = bool(sections) and c["section"] in sections
            if sections and strict and not in_sec:
                continue
            adj = float(s) + (boost if in_sec and not strict else 0.0) + (paper_boost if paper_hint and c["paper_id"] in paper_hint else 0.0)
            hits.append({**c, "score": float(s), "adj_score": adj})
        hits.sort(key=lambda h: h["adj_score"], reverse=True)
        return hits[:k]


# ----------------------------------------------------------------------------- CLI / threshold calibration demo
IN_SCOPE = [
    "What rank r did LoRA use and which weight matrices were adapted?",
    "How does QLoRA reduce memory usage during fine-tuning?",
    "What is the retrieval-augmented generation architecture proposed by Lewis et al.?",
    "Why does the Transformer use multi-head attention instead of a single attention head?",
    "What are the limitations of Self-RAG?",
    "How does Dense Passage Retrieval train its retriever?",
    "How does RAGAS measure the faithfulness of an answer?",
    "Which baselines was DoRA compared against?",
]
OUT_OF_SCOPE = [
    "What is the capital of France?",
    "How do I bake sourdough bread at home?",
    "Who won the 2022 FIFA World Cup?",
    "What is the best treatment for type 2 diabetes?",
    "Write a poem about the ocean.",
    "How do I fix a flat bicycle tire?",
]


def demo(r):
    def top1(q):
        hits = r.search(q, k=3)
        print(f"\n{q}")
        for h in hits:
            print(f"   {h['score']:.3f}  {h['cite']:28s} {h['chunk_id']:26s} {h['text'][:70]!r}")
        return hits[0]["score"]

    print("=== IN-SCOPE questions (flat retrieval) ===")
    a = [top1(q) for q in IN_SCOPE]
    print("\n=== OUT-OF-SCOPE questions ===")
    b = [top1(q) for q in OUT_OF_SCOPE]
    print(f"\nTop-1 cosine, in-scope:     mean {np.mean(a):.3f}  min {min(a):.3f}  max {max(a):.3f}")
    print(f"Top-1 cosine, out-of-scope: mean {np.mean(b):.3f}  min {min(b):.3f}  max {max(b):.3f}")
    gap = min(a) - max(b)
    print(f"Gap (min in-scope - max out-of-scope) = {gap:+.3f} -> "
          + (f"a threshold near {(min(a) + max(b)) / 2:.3f} separates these examples"
             if gap > 0 else "the score ranges overlap; the threshold needs the full benchmark"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--sections", nargs="+")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--auto", action="store_true", help="infer preferred sections from the question")
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    r = Retriever.load()
    if args.demo:
        return demo(r)
    sections = args.sections or (infer_sections(args.query) if args.auto else None)
    named = r.papers_named_in(args.query) if args.auto else None
    print(f"sections prior: {sections}  strict={args.strict}  papers named: {named}")
    for h in r.search(args.query, k=args.k, sections=sections, strict=args.strict, paper_hint=named):
        print(f"\n{h['score']:.3f} (adj {h['adj_score']:.3f})  {h['cite']}  {h['chunk_id']}  page {h['page']}\n  {h['text'][:300]}")


if __name__ == "__main__":
    main()
