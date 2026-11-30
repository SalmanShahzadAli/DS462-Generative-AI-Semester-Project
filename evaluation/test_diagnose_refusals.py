"""Tests for the refusal diagnosis.   python -m evaluation.test_diagnose_refusals"""
from evaluation.diagnose_refusals import diagnose, summarize

ITEMS = [{"qid": "q1", "gold_chunk_ids": ["A_Method_0"], "relevant_chunk_ids": ["A_Method_0", "A_Results_1"]},
         {"qid": "q2", "gold_chunk_ids": ["B_Method_0"], "relevant_chunk_ids": ["B_Method_0", "B_Intro_2"]},
         {"qid": "q3", "gold_chunk_ids": ["C_Method_0"], "relevant_chunk_ids": ["C_Method_0"]},
         {"qid": "q4", "gold_chunk_ids": [], "relevant_chunk_ids": []}]


def rec(qid, refused, answerable, hits, reason="model_refused"):
    return {"qid": qid, "type": "named", "question": "q?", "answerable": answerable, "refused": refused,
            "refusal_reason": reason if refused else None, "best_score": 0.7,
            "hits": [{"chunk_id": h, "cite": f"[{h}]"} for h in hits]}


RECORDS = [rec("q1", True, True, ["A_Method_0", "X_Method_1"]),                              # evidence present -> model over-refusal
           rec("q2", True, True, ["B_Intro_2", "X_Method_1"], reason="low_retrieval_score"),   # only a related chunk
           rec("q3", True, True, ["X_Method_1", "Y_Results_0"]),                              # nothing relevant -> retrieval failure
           rec("q4", True, False, ["X_Method_1"]),                                            # out-of-scope refusal: not counted
           rec("q5", False, True, ["A_Method_0"])]                                            # answered: not counted


def test_each_false_refusal_is_classified():
    rows = {r["qid"]: r for r in diagnose(RECORDS, ITEMS + [{"qid": "q5", "gold_chunk_ids": ["A_Method_0"]}])}
    assert set(rows) == {"q1", "q2", "q3"}
    assert rows["q1"]["gold_in_context"] and rows["q1"]["relevant_in_context"]
    assert not rows["q2"]["gold_in_context"] and rows["q2"]["relevant_in_context"]
    assert not rows["q3"]["relevant_in_context"]


def test_summary_counts():
    s = summarize(diagnose(RECORDS, ITEMS + [{"qid": "q5", "gold_chunk_ids": ["A_Method_0"]}]))
    assert s["n"] == 3 and s["no_relevant_in_context"] == 1 and s["relevant_in_context"] == 2 and s["gold_in_context"] == 1
    assert s["by_reason"] == {"model_refused": 2, "low_retrieval_score": 1}


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
