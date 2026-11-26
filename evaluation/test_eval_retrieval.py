"""Tests for the retrieval evaluation.   python -m evaluation.test_eval_retrieval"""
from evaluation.eval_retrieval import VARIANTS, best_scores, calibrate, diagnose, evaluate_variant, summarize
from phase2_rag.test_retriever import make

ITEMS = [
    {"qid": "q01", "type": "named", "answerable": True, "paper_id": "RAG", "gold_chunk_ids": ["RAG_Abstract_0"],
     "question": "retrieval augmented generation combines parametric memory"},
    {"qid": "q02", "type": "unnamed", "answerable": True, "paper_id": "QLoRA", "gold_chunk_ids": ["QLoRA_Method_0"],
     "question": "4 bit NormalFloat double quantization paged optimizers"},
    {"qid": "q03", "type": "named", "answerable": True, "paper_id": "LoRA", "gold_chunk_ids": ["LoRA_Results_0"],
     "question": "low rank adaptation matches fine tuning accuracy GLUE"},
    {"qid": "q04", "type": "oos", "answerable": False, "paper_id": None, "gold_chunk_ids": [], "question": "how to bake sourdough bread"},
]


def test_metrics_on_the_toy_index():
    rows = evaluate_variant(make(), ITEMS, VARIANTS["flat"])
    assert len(rows) == 3                                           # the out-of-scope item is not scored for retrieval
    s = summarize(rows)
    assert s["n"] == 3 and s["recall@1"] == 1.0 and s["mrr"] == 1.0 and s["paper_recall@5"] == 1.0 and s["section_recall@5"] == 1.0
    assert all(s[f"recall@{k}"] >= s["recall@1"] for k in (3, 5, 10))      # recall never decreases with k


def test_lenient_relevance_counts_extra_chunks():
    items = [{"qid": "q1", "type": "unnamed", "answerable": True, "paper_id": "LoRA", "gold_chunk_ids": ["LoRA_Results_0"],
              "relevant_chunk_ids": ["LoRA_Results_0", "LoRA_Method_0"], "question": "low rank adaptation injects trainable matrices"}]
    s = summarize(evaluate_variant(make(), items, VARIANTS["flat"]))
    assert s["lenient_recall@5"] == 1.0 and s["lenient_recall@5"] >= s["recall@5"]
    assert evaluate_variant(make(), ITEMS, VARIANTS["flat"])[0]["lenient_rank"] == 1       # no relevant list -> falls back to gold


def test_diagnose_lists_misses(capsys=None):
    import io, contextlib
    items = [{"qid": "q9", "type": "named", "answerable": True, "paper_id": "QLoRA", "gold_chunk_ids": ["Missing_Chunk_0"],
              "question": "retrieval augmented generation memory"}]                       # a gold chunk that is never retrieved
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        diagnose(make(), items, VARIANTS["flat"])
    out = buf.getvalue()
    assert "q9" in out and "Missing_Chunk_0" in out and "rank None" in out and "top:" in out


def test_rank_and_mrr_when_gold_is_second():
    rows = [{"rank": 2, "lenient_rank": 2, "paper_hit5": True, "section_hit5": True},
            {"rank": None, "lenient_rank": None, "paper_hit5": False, "section_hit5": False}]
    s = summarize(rows)
    assert s["recall@1"] == 0.0 and s["recall@3"] == 0.5 and abs(s["mrr"] - 0.25) < 1e-9


def test_every_variant_runs():
    for name, fn in VARIANTS.items():
        assert summarize(evaluate_variant(make(), ITEMS, fn))["n"] == 3, name


def test_threshold_calibration_separates_the_scores():
    cal = calibrate([0.80, 0.75, 0.70, 0.90], [0.50, 0.55, 0.60])
    assert 0.60 < cal["tau_balanced"] <= 0.70 and cal["tau_keep95"] <= 0.70
    row = min(cal["table"], key=lambda x: abs(x["tau"] - cal["tau_balanced"]))
    assert row["answered_in_scope"] == 1.0 and row["refused_out_of_scope"] == 1.0


def test_best_scores_are_raw_cosines():
    s = best_scores(make(), [i["question"] for i in ITEMS], VARIANTS["flat"])
    assert len(s) == 4 and all(-1.0 <= x <= 1.0001 for x in s) and s[3] < min(s[:3])      # out-of-scope scores lowest


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
