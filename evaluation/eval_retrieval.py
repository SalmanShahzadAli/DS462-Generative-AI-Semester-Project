"""Retrieval evaluation on the benchmark (Module 2e): Recall@k, MRR, paper/section recall, ablation over retrieval
variants, per-type breakdown (named vs unnamed = cross-paper conflation) and calibration of the refusal threshold tau.

Run from the repo root:   python -m evaluation.eval_retrieval
Reads   phase2_rag/benchmark/benchmark.jsonl      Writes  evaluation/results/retrieval_results.json (+ .csv)

Definitions (answerable questions only)
  Recall@k        share of questions with at least one gold chunk among the top-k chunks
  MRR             mean of 1 / rank of the first gold chunk (0 if it is not retrieved)
  paper_recall@5  the gold paper appears among the top-5 chunks        (catches cross-paper conflation)
  section_recall@5  a (paper, section) pair of a gold chunk appears in the top-5   (section-level recall, Track 1)
  lenient_R@5     same as Recall@5 but ANY chunk of the paper that mentions the key term counts (unnamed questions);
                  for named questions the strict and lenient sets are identical
Threshold: best raw cosine of the retrieved chunks; answerable questions should score >= tau, out-of-scope < tau.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from phase2_rag.retriever import Retriever, infer_sections

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent / "phase2_rag" / "benchmark" / "benchmark.jsonl"
RESULTS = ROOT / "results"
KS = (1, 3, 5, 10)

VARIANTS = {
    "flat (appendix kept)": lambda r, q: {"exclude": ()},
    "flat": lambda r, q: {},
    "+ section prior": lambda r, q: {"sections": infer_sections(q) or None},
    "+ paper hint": lambda r, q: {"paper_hint": r.papers_named_in(q) or None},
    "+ both (pipeline default)": lambda r, q: {"sections": infer_sections(q) or None,
                                               "paper_hint": r.papers_named_in(q) or None},
    "strict sections": lambda r, q: {"sections": infer_sections(q) or None, "strict": True},
}
DEFAULT_VARIANT = "+ both (pipeline default)"


def load_benchmark(path=BENCH):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def evaluate_variant(retriever, items, make_kwargs, ks=KS):
    rows = []
    for it in (i for i in items if i["answerable"]):
        hits = retriever.search(it["question"], k=max(ks), **make_kwargs(retriever, it["question"]))
        gold = set(it["gold_chunk_ids"])
        relevant = set(it.get("relevant_chunk_ids") or gold)
        rank = next((i for i, h in enumerate(hits, 1) if h["chunk_id"] in gold), None)
        lenient_rank = next((i for i, h in enumerate(hits, 1) if h["chunk_id"] in relevant), None)
        gold_secs = {(retriever.by_id[g]["paper_id"], retriever.by_id[g]["section"]) for g in gold}
        top5 = hits[:5]
        rows.append({"qid": it["qid"], "type": it["type"], "rank": rank, "lenient_rank": lenient_rank,
                     "paper_hit5": it["paper_id"] in {h["paper_id"] for h in top5},
                     "section_hit5": bool(gold_secs & {(h["paper_id"], h["section"]) for h in top5})})
    return rows


def summarize(rows, ks=KS):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out = {f"recall@{k}": sum(r["rank"] is not None and r["rank"] <= k for r in rows) / n for k in ks}
    out["mrr"] = sum(1 / r["rank"] for r in rows if r["rank"]) / n
    out["lenient_recall@5"] = sum(r["lenient_rank"] is not None and r["lenient_rank"] <= 5 for r in rows) / n
    out["paper_recall@5"] = sum(r["paper_hit5"] for r in rows) / n
    out["section_recall@5"] = sum(r["section_hit5"] for r in rows) / n
    out["n"] = n
    return out


def diagnose(retriever, items, make_kwargs, limit=6):
    """Print questions whose gold chunk is missing from the top-5: where the gold chunk actually ranks, and what
    was retrieved instead (raw material for the error analysis in the report)."""
    shown = 0
    for it in (i for i in items if i["answerable"]):
        hits = retriever.search(it["question"], k=len(retriever.meta), **make_kwargs(retriever, it["question"]))
        gold = set(it["gold_chunk_ids"])
        rank = next((i for i, h in enumerate(hits, 1) if h["chunk_id"] in gold), None)
        if rank is not None and rank <= 5:
            continue
        shown += 1
        print(f"\n  {it['qid']} [{it['type']}] {it['question'][:110]}")
        print(f"     gold {it['gold_chunk_ids'][:3]}  -> rank {rank} of {len(hits)}")
        for h in hits[:3]:
            tag = "GOLD" if h["chunk_id"] in gold else ("relevant" if h["chunk_id"] in (it.get("relevant_chunk_ids") or []) else "")
            print(f"     top: {h['chunk_id']:26s} {h['score']:.3f} {tag}")
        if shown >= limit:
            break


def best_scores(retriever, questions, make_kwargs, k=5):
    """Highest raw cosine among the chunks the pipeline would hand to the LLM."""
    return [max((h["score"] for h in retriever.search(q, k=k, **make_kwargs(retriever, q))), default=0.0)
            for q in questions]


def calibrate(answerable_scores, oos_scores):
    """Sweep tau. Accept (answer) a question when its best score >= tau.
    tpr = answerable questions accepted, tnr = out-of-scope questions refused."""
    a, o = np.array(answerable_scores), np.array(oos_scores)
    table = []
    for tau in np.arange(0.30, 0.951, 0.005):
        tpr, tnr = float((a >= tau).mean()), float((o < tau).mean()) if len(o) else 0.0
        table.append({"tau": round(float(tau), 3), "answered_in_scope": tpr, "refused_out_of_scope": tnr,
                      "balanced": (tpr + tnr) / 2})
    best = max(t["balanced"] for t in table)
    balanced = float(np.median([t["tau"] for t in table if abs(t["balanced"] - best) < 1e-9]))
    safe = max((t["tau"] for t in table if t["answered_in_scope"] >= 0.95), default=table[0]["tau"])
    return {"tau_balanced": balanced, "tau_keep95": float(safe), "table": table}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(BENCH))
    args = ap.parse_args()
    items = load_benchmark(args.bench)
    r = Retriever.load()
    answerable = [i for i in items if i["answerable"]]
    print(f"{len(items)} questions: {len(answerable)} answerable, {len(items) - len(answerable)} out-of-scope\n")

    results = {"variants": {}, "by_type": {}}
    header = (f"{'variant':28s}" + "".join(f"{'R@' + str(k):>7s}" for k in KS)
              + f"{'MRR':>7s}{'paper@5':>9s}{'section@5':>11s}{'lenR@5':>8s}")
    print(header + "\n" + "-" * len(header))
    for name, fn in VARIANTS.items():
        rows = evaluate_variant(r, items, fn)
        s = summarize(rows)
        results["variants"][name] = s
        results["by_type"][name] = {t: summarize([x for x in rows if x["type"] == t]) for t in sorted({x["type"] for x in rows})}
        print(f"{name:28s}" + "".join(f"{s[f'recall@{k}']:7.2f}" for k in KS) +
              f"{s['mrr']:7.2f}{s['paper_recall@5']:9.2f}{s['section_recall@5']:11.2f}{s['lenient_recall@5']:8.2f}")
    print(f"\nPer question type, variant '{DEFAULT_VARIANT}':")
    for t, s in results["by_type"][DEFAULT_VARIANT].items():
        print(f"  {t:8s} n={s['n']:2d}  R@1 {s['recall@1']:.2f}  R@5 {s['recall@5']:.2f}  MRR {s['mrr']:.2f}  "
              f"paper@5 {s['paper_recall@5']:.2f}  lenient R@5 {s['lenient_recall@5']:.2f}")
    flat_t = results["by_type"]["flat"]
    print("Per question type, variant 'flat':")
    for t, s in flat_t.items():
        print(f"  {t:8s} n={s['n']:2d}  R@1 {s['recall@1']:.2f}  R@5 {s['recall@5']:.2f}  MRR {s['mrr']:.2f}  "
              f"paper@5 {s['paper_recall@5']:.2f}  lenient R@5 {s['lenient_recall@5']:.2f}")
    print("\nQuestions whose gold chunk is NOT in the top-5 (variant 'flat'):")
    diagnose(r, items, VARIANTS["flat"])

    fn = VARIANTS[DEFAULT_VARIANT]
    cal = calibrate(best_scores(r, [i["question"] for i in answerable], fn),
                    best_scores(r, [i["question"] for i in items if not i["answerable"]], fn))
    results["threshold"] = {k: v for k, v in cal.items() if k != "table"}
    print(f"\nThreshold calibration (best raw cosine of the retrieved chunks):")
    for t in (0.55, 0.60, 0.62, 0.65, 0.70, 0.75):
        row = min(cal["table"], key=lambda x: abs(x["tau"] - t))
        print(f"  tau {row['tau']:.2f}: answers {row['answered_in_scope']:.0%} of in-scope, refuses {row['refused_out_of_scope']:.0%} of out-of-scope")
    print(f"  best balanced tau = {cal['tau_balanced']:.3f}   highest tau keeping >=95% of in-scope = {cal['tau_keep95']:.3f}")
    print("  (tau is tuned on this same benchmark - say so in the report; keep a few unseen questions for the final test)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "retrieval_results.json").write_text(json.dumps(results, indent=1))
    with open(RESULTS / "retrieval_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant"] + [f"recall@{k}" for k in KS] + ["mrr", "paper_recall@5", "section_recall@5", "lenient_recall@5"])
        for name, s in results["variants"].items():
            w.writerow([name] + [round(s[f"recall@{k}"], 3) for k in KS] + [round(s["mrr"], 3), round(s["paper_recall@5"], 3), round(s["section_recall@5"], 3), round(s["lenient_recall@5"], 3)])
    print(f"\nsaved to {RESULTS}")


if __name__ == "__main__":
    main()
