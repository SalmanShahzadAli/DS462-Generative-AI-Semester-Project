"""Tests for the generation metrics with hand-made records and a fake NLI.   python -m evaluation.test_eval_generation"""
from evaluation.eval_generation import (answer_sentences, citation_metrics, citation_support, cited_claims, faithfulness,
                                        format_metrics, lexical_support, premise_windows, quality_metrics, refusal_metrics,
                                        summarize_all, verify_claims)

CHUNKS = {"LoRA_Method_0": {"paper_id": "LoRA", "section": "Method"}, "QLoRA_Method_0": {"paper_id": "QLoRA", "section": "Method"}}


def rec(qid, answer, answerable=True, refused=False, citations=(), valid=(), invalid=(), coverage=0.0, gold_paper="LoRA",
        gold=("LoRA_Method_0",), hits=None, reason=None):
    return {"qid": qid, "type": "named" if answerable else "oos", "answerable": answerable, "refused": refused,
            "refusal_reason": reason, "answer": answer, "citations": list(citations), "valid_citations": list(valid),
            "invalid_citations": list(invalid), "citation_coverage": coverage, "gold_paper": gold_paper,
            "gold_chunk_ids": list(gold), "reference_answer": "LoRA adds low-rank matrices to attention weights.",
            "best_score": 0.7, "question": "q", "hits": hits or [{"text": "LoRA injects low rank matrices into attention weights."}]}


GOOD = rec("q1", "LoRA injects low rank matrices into attention weights [LoRA, Method].", citations=["[LoRA, Method]"],
           valid=["[LoRA, Method]"], coverage=1.0)
NO_CITE = rec("q2", "LoRA injects low rank matrices into attention weights.")
WRONG = rec("q3", "QLoRA uses quantization of the base model weights [QLoRA, Method]. It is fast.",
            citations=["[QLoRA, Method]"], valid=["[QLoRA, Method]"], coverage=0.5)
FALSE_REFUSAL = rec("q4", "Insufficient evidence: ...", refused=True, reason="model_refused")
OOS_OK = rec("q5", "Insufficient evidence: ...", answerable=False, refused=True, gold_paper=None, gold=(), reason="low_retrieval_score")
OOS_BAD = rec("q6", "GPT-4 is based on the GPT-3 architecture.", answerable=False, gold_paper=None, gold=())
ALL = [GOOD, NO_CITE, WRONG, FALSE_REFUSAL, OOS_OK, OOS_BAD]


def test_refusal_metrics():
    m = refusal_metrics(ALL)
    assert m["oos_refusal_rate"] == 0.5 and abs(m["false_refusal_rate"] - 0.25) < 1e-9
    assert m["refusal_reasons"] == {"model_refused": 1, "low_retrieval_score": 1}


def test_format_metrics_count_only_answered():
    m = format_metrics(ALL)
    assert m["n_answered"] == 4 and m["any_citation_rate"] == 0.5 and m["full_coverage_rate"] == 0.25
    assert abs(m["mean_sentence_coverage"] - (1.0 + 0 + 0.5 + 0) / 4) < 1e-9


def test_citation_metrics_paper_and_section_correctness():
    m = citation_metrics(ALL, CHUNKS)
    assert m["n_citations"] == 2 and m["validity"] == 1.0
    assert m["paper_correct"] == 0.5 and m["section_correct"] == 0.5           # LoRA/Method right, QLoRA/Method wrong paper
    assert abs(m["answers_citing_gold_paper"] - 1 / 3) < 1e-9                  # q1 cites the gold paper; q2 none; q3 wrong paper


def test_faithfulness_with_a_fake_nli():
    def fake_nli(premises, hypothesis):
        return [0.9 if "low rank" in hypothesis.lower() else 0.1 for _ in premises]
    f = faithfulness([GOOD, WRONG, OOS_BAD, FALSE_REFUSAL], fake_nli)
    assert f["per_question"]["q1"] == 1.0 and f["per_question"]["q3"] == 0.0 and f["n"] == 2 and abs(f["faithfulness"] - 0.5) < 1e-9
    sents = answer_sentences("LoRA is small now [LoRA, Method]. Ok. It matches full fine tuning quality.")
    assert len(sents) == 2 and sents[1] == "It matches full fine tuning quality." and "[LoRA" not in sents[0]


def test_premise_windows_pick_the_matching_sentences():
    text = ("Cats sleep a lot. Dogs bark at night. LoRA injects low rank matrices into attention weights. "
            "Adapters add small bottleneck layers. The weather was mild. Bananas are yellow.")
    top = premise_windows(text, "LoRA injects low rank matrices into attention weights", size=3, top=1)[0]
    assert "LoRA injects low rank matrices" in top and "Bananas" not in top
    assert premise_windows("Short text only.", "anything") == ["Short text only."]


def test_lexical_support():
    full = rec("a", "LoRA injects low rank matrices.", hits=[{"text": "LoRA injects low rank matrices into attention weights."}])
    none = rec("b", "Bananas are yellow fruits.", hits=[{"text": "LoRA injects low rank matrices into attention weights."}])
    assert lexical_support([full]) == 1.0 and lexical_support([none]) == 0.0 and abs(lexical_support([full, none]) - 0.5) < 1e-9


def test_claim_level_citation_verification():
    hits = [{"cite": "[LoRA, Method]", "text": "LoRA injects low rank matrices into attention weights. It freezes the pretrained model."},
            {"cite": "[QLoRA, Method]", "text": "QLoRA quantizes the base model to four bits using the NormalFloat data type."}]
    answer = ("LoRA injects low rank matrices into attention weights [LoRA, Method]. "
              "QLoRA quantizes the base model to four bits [LoRA, Method]. Bananas are yellow fruits [QLoRA, Method].")
    claims = cited_claims(answer)
    assert [c[1] for c in claims] == [[("LoRA", "Method")], [("LoRA", "Method")], [("QLoRA", "Method")]]

    def fake_nli(premises, hypothesis):                 # supports a claim only if the premise shares its key word
        key = hypothesis.split()[0].lower()
        return [0.9 if key in p.lower() else 0.1 for p in premises]
    res = verify_claims(answer, hits, fake_nli)
    assert [r["supported"] for r in res] == [True, False, False]            # claim 2 cites the WRONG paper; claim 3 is not supported
    rec = {"qid": "q1", "answerable": True, "refused": False, "answer": answer, "hits": hits}
    cs = citation_support([rec, {**rec, "qid": "q2", "refused": True}], fake_nli)
    assert cs["n_claims"] == 3 and abs(cs["rate"] - 1 / 3) < 1e-9 and cs["per_question"] == {"q1": 1 / 3}


def test_quality_and_summary_end_to_end():
    q = quality_metrics(ALL)
    assert q["n"] == 3 and q["rougeL"] > 0.3                                    # GOOD / NO_CITE are close to the reference
    s = summarize_all(ALL, CHUNKS, entail_fn=lambda p, h: [0.9] * len(p))
    assert set(s) == {"refusal", "format", "citations", "faithfulness", "citation_support", "lexical_support", "quality"} and s["faithfulness"]["faithfulness"] == 1.0


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
