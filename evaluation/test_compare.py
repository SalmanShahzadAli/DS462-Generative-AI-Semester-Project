"""Tests for the Base-vs-LoRA comparison with synthetic result files.   python -m evaluation.test_compare"""
import json
import tempfile
from pathlib import Path

from evaluation import compare as C
from evaluation.eval_generation import summarize_all
from evaluation.test_eval_generation import CHUNKS, FALSE_REFUSAL, GOOD, NO_CITE, OOS_BAD, OOS_OK, WRONG


def result(records):
    return {"tag": "x", "records": records, "summary": summarize_all(records, CHUNKS, entail_fn=lambda p, h: [0.9] * len(p))}


BASE = result([NO_CITE, {**WRONG, "qid": "q3b"}, FALSE_REFUSAL, OOS_BAD, OOS_OK])
LORA = result([GOOD, {**GOOD, "qid": "q2"}, {**FALSE_REFUSAL, "refused": False, "answer": GOOD["answer"], "citations": GOOD["citations"],
                                                "valid_citations": GOOD["valid_citations"], "citation_coverage": 1.0}, OOS_OK, {**OOS_OK, "qid": "q7"}])


def test_table_marks_improvements_and_regressions():
    rows = {r["metric"]: r for r in C.build_table(BASE, LORA)}
    assert rows["Answers with every sentence cited"]["verdict"] == "better"
    assert rows["Out-of-scope questions refused"]["verdict"] == "better"
    assert rows["False refusals on answerable questions"]["verdict"] == "better"          # lower is better
    assert rows["Answers with every sentence cited"]["delta"].endswith("pts")
    assert C.verdict(0.5, 0.5, True) == "=" and C.verdict(float("nan"), 0.5, True) == "="
    assert C.fmt(float("nan"), "pct") == "n/a" and C.fmt(0.5, "pct") == "50%" and C.fmt(0.4321, "num") == "0.43"


def test_common_subset_and_refusals_by_type():
    rows, n = C.common_table(BASE, LORA)
    assert n >= 1 and {r[0] for r in rows} >= {"Faithfulness (NLI)", "ROUGE-L", "Lexical support"}
    assert all(0.0 <= b <= 1.0 and 0.0 <= l <= 1.0 for _, b, l in rows if b == b and l == l)
    by = {"base": C.refusals_by_type(BASE), "lora": C.refusals_by_type(LORA)}
    assert by["base"]["named"] == [1, 3] and by["lora"]["named"][1] == 3
    md = C.common_markdown(rows, n, by)
    assert "BOTH systems" in md and "| named |" in md


def test_multi_way_table_and_plot():
    import tempfile
    from pathlib import Path
    res = {"base": BASE, "lora_v1": LORA, "lora_v2": LORA}
    rows = C.multi_table(res, ["base", "lora_v1", "lora_v2"])
    assert len(rows) == len(C.METRICS) and all(len(r["cells"]) == 3 for r in rows)
    md = C.multi_markdown(rows, ["base", "lora_v1", "lora_v2"])
    assert "Base LLM + RAG | QLoRA v1 | QLoRA v2" in md and md.count("\n") == len(rows) + 1
    with tempfile.TemporaryDirectory() as d:
        C.plot_multi(rows, ["base", "lora_v1", "lora_v2"], Path(d) / "all.png")
        assert (Path(d) / "all.png").stat().st_size > 5000


def test_files_are_written():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        C.RESULTS = d
        rows = C.build_table(BASE, LORA)
        md = C.to_markdown(rows, BASE, LORA)
        assert md.startswith("| Group |") and "QLoRA LLM + RAG" in md and md.count("\n") > len(rows)
        qids = C.pick_cases(BASE, LORA)
        assert "q6" in qids or "q4" in qids or len(qids) > 0
        text = C.cases_markdown(BASE, LORA, [r["qid"] for r in BASE["records"] if r["qid"] in {x["qid"] for x in LORA["records"]}][:2])
        assert "**Base RAG**" in text and "**QLoRA RAG**" in text
        C.plot(rows, d / "c.png")
        assert (d / "c.png").stat().st_size > 5000


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\nAll {len(tests)} tests passed.")
