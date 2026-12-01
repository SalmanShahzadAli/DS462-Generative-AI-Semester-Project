"""Tests for the demo logic with a fake retriever, fake LLMs and a fake NLI.   python -m demo.test_demo"""
from demo.app import Copilot, render_result
from phase2_rag.test_retriever import make

Q = "retrieval augmented generation memory"


def fake_nli(premises, hypothesis):
    return [0.9 if "memory" in hypothesis.lower() else 0.1 for _ in premises]


def make_copilot(lora_reply="RAG combines parametric and non-parametric memory [RAG, Abstract].", base_reply="It combines memory."):
    return Copilot(make(), lambda m: base_reply, lambda m: lora_reply, fake_nli)


def test_qlora_mode_shows_answer_claim_check_and_sources():
    left, right = make_copilot().run(Q, "QLoRA", k=3, tau=0.3)
    assert "QLoRA LLM + RAG" in left and "RAG combines parametric" in left and "✅" in left and "[RAG, Abstract]" in left
    assert "Retrieved sources" in left and "score" in left and right == ""


def test_compare_mode_runs_both_systems_on_the_same_question():
    left, right = make_copilot().run(Q, "Compare both", k=3, tau=0.3)
    assert "Base LLM + RAG" in left and "QLoRA LLM + RAG" in right
    assert "no citation" in left and "✅" in right                      # the base answer lacks a citation, the LoRA answer is verified


def test_low_similarity_question_is_refused_with_a_reason():
    left, _ = make_copilot().run("how to bake sourdough bread", "QLoRA", k=3, tau=0.3)
    assert "Insufficient evidence" in left and "threshold" in left and "not even called" in left


def test_model_refusal_and_unsupported_claims_are_visible():
    left, _ = make_copilot(lora_reply="Insufficient evidence").run(Q, "QLoRA", k=3, tau=0.3)
    assert "Insufficient evidence" in left and "judged insufficient" in left
    bad, _ = make_copilot(lora_reply="Bananas are yellow tropical fruits [RAG, Abstract]. Cats sleep often [Fake, Method].").run(Q, "QLoRA", k=3, tau=0.3)
    assert "⚠️" in bad and "[Fake, Method]" in bad


def test_render_without_verification_still_works():
    out = {"refused": False, "answer": "A [X, Y].", "invalid_citations": [], "citations": ["[X, Y]"], "best_score": 0.8,
           "hits": [{"cite": "[X, Y]", "score": 0.8, "page": 3, "text": "some passage text"}]}
    md = render_result("T", out)
    assert "### T" in md and "A [X, Y]." in md and "page 3" in md and "Claim-level" not in md


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
