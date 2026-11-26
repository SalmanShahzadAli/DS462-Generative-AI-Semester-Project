"""Tests for the RAG pipeline logic with a fake retriever and a fake LLM (no model download).
Run from the repo root:   python -m phase2_rag.test_rag_pipeline
"""
from phase2_rag.rag_pipeline import (FALLBACK_MESSAGE, RAGPipeline, build_messages, is_refusal,
                                     sentence_citation_coverage)
from phase2_rag.test_retriever import make


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, messages):
        self.calls.append(messages)
        return self.reply


Q_IN = "retrieval augmented generation memory"      # matches the RAG chunks of the toy index
Q_OUT = "how to bake sourdough bread"


def pipe(reply, **kw):
    llm = FakeLLM(reply)
    return RAGPipeline(make(), llm, k=3, tau=0.3, **kw), llm


def test_grounded_answer_with_valid_citation():
    rag, llm = pipe("RAG combines parametric and non-parametric memory [RAG, Abstract].")
    out = rag.answer(Q_IN)
    assert not out["refused"] and out["valid_citations"] == ["[RAG, Abstract]"] and out["invalid_citations"] == []
    assert out["citation_coverage"] == 1.0 and len(llm.calls) == 1


def test_unknown_citation_is_flagged_and_can_be_stripped():
    reply = "RAG combines memories [RAG, Abstract]. It beats everything [Chinchilla, Results]."
    flagged, _ = pipe(reply)
    out = flagged.answer(Q_IN)
    assert out["invalid_citations"] == ["[Chinchilla, Results]"] and "[Chinchilla, Results]" in out["answer"]
    stripped, _ = pipe(reply, enforce="strip")
    out2 = stripped.answer(Q_IN)
    assert "Chinchilla" not in out2["answer"] and "[RAG, Abstract]" in out2["answer"]


def test_low_similarity_refuses_without_calling_the_llm():
    rag, llm = pipe("should never be used")
    out = rag.answer(Q_OUT)
    assert out["refused"] and out["refusal_reason"] == "low_retrieval_score"
    assert out["answer"] == FALLBACK_MESSAGE and llm.calls == []


def test_model_can_refuse_itself():
    rag, _ = pipe("Insufficient evidence")
    out = rag.answer(Q_IN)
    assert out["refused"] and out["refusal_reason"] == "model_refused" and out["answer"] == FALLBACK_MESSAGE


def test_missing_citations_lower_the_coverage():
    rag, _ = pipe("RAG combines parametric and non-parametric memory.")
    out = rag.answer(Q_IN)
    assert not out["refused"] and out["citations"] == [] and out["citation_coverage"] == 0.0
    assert abs(sentence_citation_coverage("A is true [RAG, Abstract]. B is true. C is true [RAG, Abstract].") - 2 / 3) < 1e-9


def test_keep_text_adds_chunk_text_and_defaults_are_evidence_based():
    rag, _ = pipe("RAG combines parametric and non-parametric memory [RAG, Abstract].")
    assert "text" not in rag.answer(Q_IN)["hits"][0] and "text" in rag.answer(Q_IN, keep_text=True)["hits"][0]
    fresh = RAGPipeline(make(), FakeLLM("x"))
    assert fresh.tau == 0.66 and fresh.use_sections is False and fresh.use_papers is True


def test_prompt_contains_rules_headers_and_question():
    hits = make().search(Q_IN, k=2)
    msgs = build_messages("What is RAG?", hits)
    assert msgs[0]["role"] == "system" and "ONLY" in msgs[0]["content"] and "Insufficient evidence" in msgs[0]["content"]
    assert hits[0]["cite"] in msgs[1]["content"] and "Question: What is RAG?" in msgs[1]["content"]
    assert is_refusal("  insufficient evidence: nothing found") and not is_refusal("The paper shows ...")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
