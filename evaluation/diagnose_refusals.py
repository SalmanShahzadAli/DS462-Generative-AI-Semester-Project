"""Why did the system refuse an answerable question?  Separates RETRIEVAL failures from MODEL over-refusals.

For every answerable benchmark question that was refused, check whether the evidence chunk (gold) or any chunk that
mentions the key term (relevant) was actually in the context the model saw:
  context lacked the evidence  -> retrieval failure: refusing was the correct reaction to what the model was given
  context contained the evidence -> model over-refusal: a generation / training problem

Run from the repo root:   python -m evaluation.diagnose_refusals --tag lora_v2 lora_v1 base
Reads evaluation/results/gen_<tag>.json and phase2_rag/benchmark/benchmark.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BENCH = ROOT.parent / "phase2_rag" / "benchmark" / "benchmark.jsonl"


def diagnose(records, items):
    by_qid = {i["qid"]: i for i in items}
    rows = []
    for r in records:
        if not (r["answerable"] and r["refused"]):
            continue
        it = by_qid[r["qid"]]
        ctx = {h["chunk_id"] for h in r["hits"]}
        gold = set(it["gold_chunk_ids"])
        relevant = set(it.get("relevant_chunk_ids") or gold)
        rows.append({"qid": r["qid"], "type": r["type"], "question": r["question"], "reason": r["refusal_reason"],
                     "best_score": r["best_score"], "gold_in_context": bool(gold & ctx),
                     "relevant_in_context": bool(relevant & ctx), "context": [h["cite"] for h in r["hits"]]})
    return rows


def summarize(rows):
    n = len(rows)
    return {"n": n,
            "by_reason": dict(Counter(r["reason"] for r in rows)),
            "no_relevant_in_context": sum(not r["relevant_in_context"] for r in rows),
            "relevant_in_context": sum(r["relevant_in_context"] for r in rows),
            "gold_in_context": sum(r["gold_in_context"] for r in rows),
            "by_type": {t: sum(r["type"] == t for r in rows) for t in sorted({r["type"] for r in rows})}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", default=["lora_v2"])
    args = ap.parse_args()
    items = [json.loads(l) for l in open(BENCH, encoding="utf-8")]
    for tag in args.tag:
        res = json.loads((RESULTS / f"gen_{tag}.json").read_text())
        rows = diagnose(res["records"], items)
        s = summarize(rows)
        print(f"\n===== {tag}: {s['n']} false refusals {s['by_type']} | reasons {s['by_reason']}")
        for r in rows:
            where = ("EVIDENCE IN CONTEXT -> model over-refused" if r["gold_in_context"]
                     else "related chunk in context (not the evidence sentence)" if r["relevant_in_context"]
                     else "NOTHING relevant in context -> retrieval failure")
            print(f"  {r['qid']} [{r['type']:7s}] score {r['best_score']:.2f} via {r['reason']:20s} {where}\n"
                  f"       {r['question'][:100]}\n       context: {', '.join(r['context'])}")
        if s["n"]:
            print(f"  => {s['no_relevant_in_context']} of {s['n']} had no relevant chunk in the context (retrieval failure); "
                  f"{s['relevant_in_context']} had one (of which {s['gold_in_context']} had the exact evidence chunk).")
        (RESULTS / f"refusal_diagnosis_{tag}.json").write_text(json.dumps({"summary": s, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
