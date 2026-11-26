"""Tests for the benchmark builder with toy chunks and a fake LLM.   python -m phase2_rag.test_benchmark"""
import json
import tempfile
from pathlib import Path

from phase2_rag import benchmark as B

S1 = "LoRA freezes the pretrained weights and injects trainable rank decomposition matrices into each layer."
S2 = "We use a rank of 8 on the query and value projection matrices for all GPT-3 experiments."
S3 = "Training is performed with the Adam optimizer and a linear learning rate decay schedule."
S4 = "Hu et al. report no additional inference latency because the update can be merged into the weights."


def chunk(cid, paper, section, text, title="LoRA: Low-Rank Adaptation of Large Language Models"):
    return {"chunk_id": cid, "paper_id": paper, "section": section, "text": text, "title": title,
            "n_words": len(text.split()) + 200, "page": 1}


CHUNKS = [chunk("LoRA_Method_0", "LoRA", "Method", f"{S1} {S2}"),
          chunk("LoRA_Method_1", "LoRA", "Method", f"{S2} {S3}"),                    # S2 sits in the overlap of both
          chunk("LoRA_Results_0", "LoRA", "Results", S4),
          chunk("QLoRA_Method_0", "QLoRA", "Method", "QLoRA uses the NormalFloat data type for 4-bit quantization. " + S3,
                title="QLoRA: Efficient Finetuning of Quantized LLMs")]


def test_best_evidence_returns_a_verbatim_sentence():
    ev = B.best_evidence(CHUNKS[0]["text"], "It freezes the pretrained weights and adds trainable rank decomposition matrices.")
    assert ev == S1 and ev in CHUNKS[0]["text"]
    assert B.best_evidence(CHUNKS[0]["text"], "Bananas are yellow fruits grown in tropical climates.") == ""


def test_gold_chunks_include_overlap_duplicates_and_respect_paper():
    assert B.resolve_gold(S2, CHUNKS, "LoRA") == ["LoRA_Method_0", "LoRA_Method_1"]
    assert B.resolve_gold(S3, CHUNKS, "QLoRA") == ["QLoRA_Method_0"]
    assert B.resolve_gold(S3, CHUNKS, "LoRA") == ["LoRA_Method_1"]
    assert B.resolve_gold("not in any chunk", CHUNKS) == []
    assert B.resolve_gold("  THE adam   OPTIMIZER ", CHUNKS, "LoRA") == ["LoRA_Method_1"]     # whitespace/case-insensitive


def test_keyword_evidence_and_find(capsys=None):
    assert B.evidence_from_keyword(["NF4", "NormalFloat"], "QLoRA", CHUNKS).startswith("QLoRA uses the NormalFloat")
    assert B.evidence_from_keyword("NormalFloat", "LoRA", CHUNKS) == ""


def test_keyword_chunks_is_a_superset_of_the_sentence_chunks():
    extra = chunk("QLoRA_Results_0", "QLoRA", "Results", "NormalFloat also gives the best accuracy in our ablation study across models.",
                  title="QLoRA: Efficient Finetuning of Quantized LLMs")
    ids = B.keyword_chunks(["NormalFloat"], "QLoRA", CHUNKS + [extra])
    assert ids == ["QLoRA_Method_0", "QLoRA_Results_0"] and B.keyword_chunks("NormalFloat", "LoRA", CHUNKS) == []


def test_parse_draft_and_paper_naming():
    assert B.parse_draft("Question: What rank did LoRA use for GPT-3?\nAnswer: A rank of 8.") == ("What rank did LoRA use for GPT-3?", "A rank of 8.")
    assert B.parse_draft("no format here") is None
    c = CHUNKS[0]
    assert B.ensure_paper_named("What rank was used?", c) == "In the LoRA paper, what rank was used?"
    assert B.ensure_paper_named("What rank did LoRA use?", c) == "What rank did LoRA use?"


def test_sample_respects_quotas_and_per_paper_cap():
    pool = [chunk(f"P{p}_Method_{i}", f"P{p}", "Method", "x " * 150) for p in range(6) for i in range(5)] \
         + [chunk(f"P{p}_Results_0", f"P{p}", "Results", "x " * 150) for p in range(6)]
    picked = B.sample_chunks(pool, n=12, seed=1, max_per_paper=2)
    per_paper = {}
    for c in picked:
        per_paper[c["paper_id"]] = per_paper.get(c["paper_id"], 0) + 1
    assert max(per_paper.values()) <= 2 and {c["section"] for c in picked} <= set(B.QUOTAS)
    assert picked == B.sample_chunks(pool, n=12, seed=1, max_per_paper=2)                   # deterministic


def test_draft_filters_bad_outputs_and_end_to_end_build():
    replies = iter(["Question: What does LoRA inject into each layer of the model?\nAnswer: Trainable rank decomposition matrices.",
                    "Question: What does the passage say about training?\nAnswer: It uses Adam.",     # mentions 'the passage' -> dropped
                    "garbage without the format"])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        rows = B.draft(n=3, generate_fn=lambda m: next(replies), out=d / "drafts.jsonl",
                       chunks=[c for c in CHUNKS if c["n_words"] >= 120] * 1)
        assert 1 <= len(rows) <= 3 and all("passage" not in r["question"].lower() for r in rows)
        reviewed = [{"draft_id": "d001", "paper_id": "LoRA", "section": "Method", "chunk_id": "LoRA_Method_0",
                     "question": "What does LoRA inject into each layer?", "answer": "Rank decomposition matrices.",
                     "evidence": S1, "decision": "keep"},
                    {"draft_id": "d002", "paper_id": "LoRA", "section": "Results", "chunk_id": "LoRA_Results_0",
                     "question": "dropped", "answer": "x", "evidence": S4, "decision": "drop"},
                    {"draft_id": "d003", "paper_id": "LoRA", "section": "Results", "chunk_id": "LoRA_Results_0",
                     "question": "Does LoRA add inference latency?", "answer": "No.", "evidence": S4, "decision": "keep"}]
        (d / "reviewed.jsonl").write_text("\n".join(json.dumps(r) for r in reviewed))
        (d / "manual.json").write_text(json.dumps([
            {"type": "unnamed", "paper_id": "QLoRA", "keyword": ["NormalFloat"], "question": "Which method uses NormalFloat?", "reference_answer": "QLoRA"},
            {"type": "oos", "question": "What is the capital of France?", "reference_answer": "Insufficient evidence"}]))
        items = B.build(bench_dir=d, chunks=CHUNKS)
        assert [it["type"] for it in items] == ["named", "named", "unnamed", "oos"]
        assert items[0]["gold_chunk_ids"] == ["LoRA_Method_0"] and items[1]["section"] == "Results"
        assert items[2]["gold_chunk_ids"] == ["QLoRA_Method_0"] and items[3]["gold_chunk_ids"] == [] and not items[3]["answerable"]
        assert items[0]["relevant_chunk_ids"] == items[0]["gold_chunk_ids"] and items[2]["relevant_chunk_ids"] == ["QLoRA_Method_0"]
        assert [it["qid"] for it in items] == ["q01", "q02", "q03", "q04"]
        assert (d / "benchmark.jsonl").read_text().count("\n") == 4


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
