"""Tests for the retrieval logic with a tiny fake embedder (no model download needed).
Run from the repo root:   python -m phase2_rag.test_retriever
"""
import re
import zlib

import numpy as np

from phase2_rag.retriever import Retriever, build_aliases, infer_papers, infer_sections

DIM = 256


def fake_embed(texts):
    """Bag-of-words hashing -> unit vectors, so overlapping words mean high cosine similarity."""
    out = np.zeros((len(texts), DIM), dtype="float32")
    for r, t in enumerate(texts):
        for w in re.findall(r"[a-z0-9]+", t.lower()):
            out[r, zlib.crc32(w.encode()) % DIM] += 1.0
        n = np.linalg.norm(out[r])
        out[r] /= n if n else 1.0
    return out


class FlatIP:                                           # same .search contract as faiss.IndexFlatIP
    def __init__(self, x):
        self.x = x

    def search(self, q, k):
        sims = q @ self.x.T
        ids = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, ids, axis=1), ids


META = [
    {"chunk_id": "LoRA_Method_0", "paper_id": "LoRA", "section": "Method", "cite": "[LoRA, Method]",
     "text": "low rank adaptation injects trainable rank decomposition matrices into attention weights"},
    {"chunk_id": "LoRA_Results_0", "paper_id": "LoRA", "section": "Results", "cite": "[LoRA, Results]",
     "text": "low rank adaptation matches fine tuning accuracy on GLUE benchmark results"},
    {"chunk_id": "QLoRA_Method_0", "paper_id": "QLoRA", "section": "Method", "cite": "[QLoRA, Method]",
     "text": "quantized 4 bit NormalFloat double quantization paged optimizers reduce memory"},
    {"chunk_id": "RAG_Abstract_0", "paper_id": "RAG", "section": "Abstract", "cite": "[RAG, Abstract]",
     "text": "retrieval augmented generation combines parametric and non parametric memory"},
    {"chunk_id": "RAG_Discussion_0", "paper_id": "RAG", "section": "Discussion", "cite": "[RAG, Discussion]",
     "text": "limitations of retrieval augmented generation include retrieval collapse"},
]


ROWS = [{"paper_id": "LoRA", "title": "LoRA: Low-Rank Adaptation of Large Language Models", "authors": "Edward Hu; Yelong Shen"},
        {"paper_id": "QLoRA", "title": "QLoRA: Efficient Finetuning of Quantized LLMs", "authors": "Tim Dettmers; Artidoro Pagnoni"},
        {"paper_id": "RAG", "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "authors": "Patrick Lewis; Ethan Perez"},
        {"paper_id": "SelfRAG", "title": "Self-RAG: Learning to Retrieve, Generate, and Critique", "authors": "Akari Asai; Zeqiu Wu"},
        {"paper_id": "LostMiddle", "title": "Lost in the Middle: How Language Models Use Long Contexts", "authors": "Nelson Liu; Kevin Lin"}]


def make():
    return Retriever(FlatIP(fake_embed([m["text"] for m in META])), META, fake_embed, use_prefix=False, papers_rows=ROWS)


def test_infer_sections():
    assert infer_sections("What are the limitations of Self-RAG?")[0] == "Discussion"
    assert "Results" in infer_sections("Which baselines was DoRA compared against?")
    assert "Method" in infer_sections("How does QLoRA reduce memory usage?")
    assert infer_sections("What is retrieval augmented generation?")[:2] == ["Abstract", "Introduction"]
    assert infer_sections("Tell me about cats") == []


def test_best_hit_is_the_matching_chunk():
    hits = make().search("how does QLoRA quantization reduce memory", k=3)
    assert hits[0]["chunk_id"] == "QLoRA_Method_0"
    assert all(-1.0 <= h["score"] <= 1.0001 for h in hits)
    assert hits == sorted(hits, key=lambda h: h["adj_score"], reverse=True)


def test_strict_section_filter():
    hits = make().search("low rank adaptation", k=5, sections=["Results"], strict=True)
    assert [h["chunk_id"] for h in hits] == ["LoRA_Results_0"]          # fewer than k is fine: nothing else qualifies


def test_soft_boost_reorders_but_keeps_raw_score():
    r = make()
    flat = r.search("low rank adaptation", k=2)
    boosted = r.search("low rank adaptation", k=2, sections=["Results"], boost=0.5)
    assert boosted[0]["chunk_id"] == "LoRA_Results_0"
    top = next(h for h in boosted if h["chunk_id"] == "LoRA_Results_0")
    base = next(h for h in flat if h["chunk_id"] == "LoRA_Results_0")
    assert abs(top["score"] - base["score"]) < 1e-6 and abs(top["adj_score"] - top["score"] - 0.5) < 1e-6


def test_paper_filter_and_out_of_scope_scores_low():
    r = make()
    assert {h["paper_id"] for h in r.search("retrieval augmented generation", k=5, papers={"RAG"})} == {"RAG"}
    in_scope = r.search("retrieval augmented generation memory", k=1)[0]["score"]
    off_topic = r.search("how to bake sourdough bread", k=1)[0]["score"]
    assert in_scope > 0.4 > off_topic


def test_infer_papers_from_names_and_first_authors():
    al, su = build_aliases(ROWS)
    assert infer_papers("What are the limitations of Self-RAG?", al, su) == {"SelfRAG"}
    assert infer_papers("How does QLoRA reduce memory?", al, su) == {"QLoRA"}
    assert infer_papers("What architecture did Lewis et al. propose?", al, su) == {"RAG"}
    assert infer_papers("Why is the position of evidence in Lost in the Middle important?", al, su) == {"LostMiddle"}
    assert infer_papers("What is the capital of France?", al, su) == set()
    assert "LoRA" in infer_papers("Which rank did Hu et al. use?", al, su)


def test_paper_hint_boosts_named_paper():
    r = make()
    flat = r.search("retrieval augmented generation", k=5)
    hinted = r.search("retrieval augmented generation", k=5, paper_hint={"RAG"}, paper_boost=0.5)
    assert all(h["paper_id"] == "RAG" for h in hinted[:2])
    assert {h["chunk_id"] for h in flat} == {h["chunk_id"] for h in hinted}      # a prior reorders, it never removes


def test_appendix_excluded_by_default():
    meta = META + [{"chunk_id": "Llama2_Appendix_0", "paper_id": "Llama2", "section": "Appendix", "cite": "[Llama2, Appendix]",
                    "text": "how do I bake sourdough bread at home with flour water and salt"}]
    r = Retriever(FlatIP(fake_embed([m["text"] for m in meta])), meta, fake_embed, use_prefix=False)
    assert r.search("bake sourdough bread", k=1)[0]["section"] != "Appendix"
    assert r.search("bake sourdough bread", k=1, exclude=())[0]["section"] == "Appendix"


def test_real_faiss_matches_numpy_index():
    try:
        import faiss
    except ImportError:
        print("      (faiss not installed here - skipped)")
        return
    x = fake_embed([m["text"] for m in META])
    idx = faiss.IndexFlatIP(DIM)
    idx.add(x)
    q = fake_embed(["limitations of retrieval collapse"])
    s1, i1 = idx.search(q, len(META))
    s2, i2 = FlatIP(x).search(q, len(META))
    assert np.allclose(s1, s2, atol=1e-5)            # same scores (tied zero-score chunks may be ordered differently)
    assert i1[0][0] == i2[0][0]                      # same best chunk


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
