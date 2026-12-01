"""Base RAG vs QLoRA RAG: side-by-side tables, a figure and a failure-case file for the IEEE report.

Run from the repo root after both evaluations exist:
    python -m evaluation.compare                                   # base vs lora_v1
    python -m evaluation.compare --base base --lora lora_v1 --cases q08 q42 q16
Reads   evaluation/results/gen_<tag>.json
Writes  evaluation/results/comparison_<lora tag>.md / .csv / .png   (table + chart for the report)
        evaluation/results/comparison_common_<tag>.md   (questions answered by both; refusals by question type)
        evaluation/results/comparison_cases_<tag>.md    (the same questions answered by both systems)
    python -m evaluation.compare --all base lora_v1 lora_v2   ->  comparison_all.md / .png  (one table, all systems)
"""
import argparse
import csv
import json
import math
from pathlib import Path

from evaluation.eval_generation import format_metrics, lexical_support, mean, quality_metrics

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

# (group, label, path into the summary, higher_is_better, format)
METRICS = [
    ("Refusal", "Out-of-scope questions refused", ("refusal", "oos_refusal_rate"), True, "pct"),
    ("Refusal", "False refusals on answerable questions", ("refusal", "false_refusal_rate"), False, "pct"),
    ("Format", "Answers with at least one citation", ("format", "any_citation_rate"), True, "pct"),
    ("Format", "Answers with every sentence cited", ("format", "full_coverage_rate"), True, "pct"),
    ("Format", "Mean sentence citation coverage", ("format", "mean_sentence_coverage"), True, "num"),
    ("Citations", "Citations that were actually retrieved", ("citations", "validity"), True, "pct"),
    ("Citations", "Cited paper = gold paper", ("citations", "paper_correct"), True, "pct"),
    ("Citations", "Cited (paper, section) = gold", ("citations", "section_correct"), True, "pct"),
    ("Citations", "Answers citing the gold paper", ("citations", "answers_citing_gold_paper"), True, "pct"),
    ("Citations", "Cited sentences supported by the cited passage (NLI)", ("citation_support", "rate"), True, "pct"),
    ("Quality", "Faithfulness (NLI, sentence level)", ("faithfulness", "faithfulness"), True, "num"),
    ("Quality", "Lexical support", ("lexical_support",), True, "num"),
    ("Quality", "ROUGE-L against the reference", ("quality", "rougeL"), True, "num"),
]


def load(tag, results=RESULTS):
    return json.loads((Path(results) / f"gen_{tag}.json").read_text())


def get(summary, path):
    v = summary
    try:
        for k in path:
            v = v[k]
    except (KeyError, TypeError):                 # summaries saved before a metric existed
        return float("nan")
    return v


def fmt(v, kind):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{100 * v:.0f}%" if kind == "pct" else f"{v:.2f}"


def verdict(b, l, higher):
    if any(x is None or (isinstance(x, float) and math.isnan(x)) for x in (b, l)) or abs(l - b) < 1e-9:
        return "="
    return "better" if (l > b) == higher else "worse"


def build_table(base, lora):
    rows = []
    for group, label, path, higher, kind in METRICS:
        b, l = get(base["summary"], path), get(lora["summary"], path)
        delta = "n/a" if any(isinstance(x, float) and math.isnan(x) for x in (b, l)) else (
            f"{100 * (l - b):+.0f} pts" if kind == "pct" else f"{l - b:+.2f}")
        rows.append({"group": group, "metric": label, "base": fmt(b, kind), "lora": fmt(l, kind), "delta": delta,
                     "verdict": verdict(b, l, higher), "_b": b, "_l": l, "_kind": kind})
    return rows


def to_markdown(rows, base, lora):
    n_b, n_l = base["summary"]["format"]["n_answered"], lora["summary"]["format"]["n_answered"]
    out = ["| Group | Metric | Base LLM + RAG | QLoRA LLM + RAG | Change |", "|---|---|---|---|---|"]
    out += [f"| {r['group']} | {r['metric']} | {r['base']} | {r['lora']} | {r['delta']} ({r['verdict']}) |" for r in rows]
    out.append("")
    out.append(f"Answered questions: base {n_b}, QLoRA {n_l}. Citation metrics are computed over "
               f"{base['summary']['citations']['n_citations']} (base) and {lora['summary']['citations']['n_citations']} "
               f"(QLoRA) citations. Same 46 benchmark questions, same retrieval, same threshold.")
    return "\n".join(out)


def refusals_by_type(res):
    """{question type: (refused, total)} over answerable questions."""
    d = {}
    for r in res["records"]:
        if r["answerable"]:
            t = d.setdefault(r["type"], [0, 0])
            t[0] += bool(r["refused"])
            t[1] += 1
    return d


def common_table(base, lora):
    """Quality metrics on the questions that BOTH systems answered (a system that refuses more is otherwise judged on an
    easier subset). -> (list of (metric, base value, lora value), number of common questions)."""
    b = {r["qid"]: r for r in base["records"]}
    l = {r["qid"]: r for r in lora["records"]}
    common = [q for q in b if q in l and b[q]["answerable"] and not b[q]["refused"] and not l[q]["refused"]]
    rb, rl = [b[q] for q in common], [l[q] for q in common]
    fb, fl = base["summary"]["faithfulness"]["per_question"], lora["summary"]["faithfulness"]["per_question"]
    rows = [("Faithfulness (NLI)", mean(fb[q] for q in common if q in fb), mean(fl[q] for q in common if q in fl)),
            ("Lexical support", lexical_support(rb), lexical_support(rl)),
            ("ROUGE-L", quality_metrics(rb)["rougeL"], quality_metrics(rl)["rougeL"]),
            ("Answers with at least one citation", format_metrics(rb)["any_citation_rate"], format_metrics(rl)["any_citation_rate"]),
            ("Answers with every sentence cited", format_metrics(rb)["full_coverage_rate"], format_metrics(rl)["full_coverage_rate"])]
    return rows, len(common)


def common_markdown(rows, n, by_type):
    out = [f"Questions answered by BOTH systems (n = {n}):", "", "| Metric | Base LLM + RAG | QLoRA LLM + RAG | Change |", "|---|---|---|---|"]
    out += [f"| {m} | {b:.2f} | {l:.2f} | {l - b:+.2f} |" for m, b, l in rows]
    out += ["", "Refusals on answerable questions by question type (refused / total):", "", "| Type | Base | QLoRA |", "|---|---|---|"]
    for t in sorted(set(by_type["base"]) | set(by_type["lora"])):
        b, l = by_type["base"].get(t, [0, 0]), by_type["lora"].get(t, [0, 0])
        out.append(f"| {t} | {b[0]} / {b[1]} | {l[0]} / {l[1]} |")
    return "\n".join(out)


NAMES = {"base": "Base LLM + RAG", "lora_v1": "QLoRA v1", "lora_v2": "QLoRA v2"}


def multi_table(results, tags):
    """One row per metric with one value per system (results: tag -> loaded gen_<tag>.json)."""
    rows = []
    for group, label, path, higher, kind in METRICS:
        vals = [get(results[t]["summary"], path) for t in tags]
        rows.append({"group": group, "metric": label, "cells": [fmt(v, kind) for v in vals], "_vals": vals, "_kind": kind})
    return rows


def multi_markdown(rows, tags):
    names = [NAMES.get(t, t) for t in tags]
    out = ["| Group | Metric | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    out += [f"| {r['group']} | {r['metric']} | " + " | ".join(r["cells"]) + " |" for r in rows]
    return "\n".join(out)


def plot_multi(rows, tags, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pct = [r for r in rows if r["_kind"] == "pct" and all(v == v for v in r["_vals"])]
    n, h = len(tags), 0.8 / len(tags)
    fig, ax = plt.subplots(figsize=(8.5, 0.62 * len(pct) + 1.5))
    for j, t in enumerate(tags):
        ys = [i + (j - (n - 1) / 2) * h for i in range(len(pct))]
        ax.barh(ys, [r["_vals"][j] for r in pct], height=h * 0.9, label=NAMES.get(t, t))
        for y, r in zip(ys, pct):
            ax.text(r["_vals"][j] + 0.01, y, f"{100 * r['_vals'][j]:.0f}%", va="center", fontsize=7)
    ax.set_yticks(range(len(pct))); ax.set_yticklabels([r["metric"] for r in pct], fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, 1.12); ax.set_xlabel("share of questions / citations"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150)


def pick_cases(base, lora, k=6):
    """Questions worth showing: wrong refusals, out-of-scope answers, invalid citations, least faithful answers."""
    def bad(records, faith):
        s = []
        for r in records:
            if (r["answerable"] and r["refused"]) or (not r["answerable"] and not r["refused"]) or r["invalid_citations"]:
                s.append(r["qid"])
        s += [q for q, _ in sorted(faith.items(), key=lambda kv: kv[1])[:3]]
        return s
    seen, out = set(), []
    for q in bad(base["records"], base["summary"]["faithfulness"]["per_question"]) + \
             bad(lora["records"], lora["summary"]["faithfulness"]["per_question"]):
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out[:k]


def cases_markdown(base, lora, qids):
    b = {r["qid"]: r for r in base["records"]}
    l = {r["qid"]: r for r in lora["records"]}
    out = []
    for q in qids:
        if q not in b or q not in l:
            continue
        out += [f"### {q} [{b[q]['type']}] {b[q]['question']}",
                f"*Reference:* {b[q]['reference_answer']}  ", f"*Best retrieval score:* {b[q]['best_score']:.2f}", "",
                f"**Base RAG** (refused: {b[q]['refused']}): {b[q]['answer']}", "",
                f"**QLoRA RAG** (refused: {l[q]['refused']}): {l[q]['answer']}", ""]
    return "\n".join(out)


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pct = [r for r in rows if r["_kind"] == "pct" and r["_b"] == r["_b"] and r["_l"] == r["_l"]]
    labels = [r["metric"] for r in pct]
    y = range(len(pct))
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(pct) + 1.4))
    ax.barh([i + 0.2 for i in y], [r["_b"] for r in pct], height=0.38, label="Base LLM + RAG")
    ax.barh([i - 0.2 for i in y], [r["_l"] for r in pct], height=0.38, label="QLoRA LLM + RAG")
    for i, r in zip(y, pct):
        ax.text(r["_b"] + 0.01, i + 0.2, f"{100 * r['_b']:.0f}%", va="center", fontsize=8)
        ax.text(r["_l"] + 0.01, i - 0.2, f"{100 * r['_l']:.0f}%", va="center", fontsize=8)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xlim(0, 1.12); ax.set_xlabel("share of questions / citations"); ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="base")
    ap.add_argument("--lora", default="lora_v1")
    ap.add_argument("--cases", nargs="+")
    ap.add_argument("--all", nargs="+", help="N-way table for the report, e.g. --all base lora_v1 lora_v2")
    args = ap.parse_args()
    if args.all:
        results = {t: load(t) for t in args.all}
        rows = multi_table(results, args.all)
        md = multi_markdown(rows, args.all)
        print(md)
        (RESULTS / "comparison_all.md").write_text(md)
        plot_multi(rows, args.all, RESULTS / "comparison_all.png")
        print(f"\nsaved comparison_all.md / .png in {RESULTS}")
        return
    base, lora = load(args.base), load(args.lora)
    tag = args.lora
    rows = build_table(base, lora)
    md = to_markdown(rows, base, lora)
    print(md)
    rows_c, n_c = common_table(base, lora)
    by_type = {"base": refusals_by_type(base), "lora": refusals_by_type(lora)}
    cm = common_markdown(rows_c, n_c, by_type)
    print("\n" + cm)
    (RESULTS / f"comparison_common_{tag}.md").write_text(cm)
    qids = args.cases or pick_cases(base, lora)
    (RESULTS / f"comparison_{tag}.md").write_text(md)
    (RESULTS / f"comparison_cases_{tag}.md").write_text(cases_markdown(base, lora, qids))
    with open(RESULTS / f"comparison_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "base", "lora", "delta", "verdict"])
        w.writerows([[r["group"], r["metric"], r["base"], r["lora"], r["delta"], r["verdict"]] for r in rows])
    plot(rows, RESULTS / f"comparison_{tag}.png")
    print(f"\ncases shown in comparison_cases_{tag}.md: {qids}\nsaved comparison_{tag}.md / .csv / .png in {RESULTS}")


if __name__ == "__main__":
    main()
