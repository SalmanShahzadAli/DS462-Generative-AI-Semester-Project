"""Module 2f: evaluate the generation side of the RAG system on the benchmark.

Run from the repo root (GPU):
    python -m evaluation.eval_generation --tag base                                  # Base LLM + RAG
    python -m evaluation.eval_generation --tag lora_v1 --adapter phase3_peft/adapters/qlora_v1    # after Phase 3
    python -m evaluation.eval_generation --tag base --limit 10                       # quick smoke test
    python -m evaluation.eval_generation --tag base --rescore                        # recompute metrics from saved answers
Writes  evaluation/results/gen_<tag>.json  (summary + every answer, for the error analysis)

Metrics
  Refusal       out-of-scope refusal rate (should be high), false-refusal rate on answerable questions (should be low)
  Format        share of answers with >= 1 citation, with EVERY sentence cited, mean sentence coverage
  Citations     validity (cited [Paper, Section] was really retrieved), paper-correct (cited paper = gold paper),
                section-correct ((paper, section) of a gold chunk), and share of answers citing the gold paper
  Verification  claim-level citation verification: each cited sentence is checked against the passage it cites
  Faithfulness  share of answer sentences entailed by the retrieved text (NLI model, checked against the best-matching
                3-sentence windows of every retrieved chunk, because NLI models are weak on 300-word premises);
                unsupported = 1 - this.   Lexical support = share of the answer's content words found in the context.
  Quality       ROUGE-L F1 against the reference answer (BERTScore F1 with --bertscore)
All answer-level metrics are computed over answered (non-refused) answerable questions unless stated otherwise.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from phase2_rag.benchmark import sentences as split_sentences
from phase2_rag.benchmark import words
from phase2_rag.rag_pipeline import CITE_RE, RAGPipeline, load_llm
from phase2_rag.retriever import Retriever

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent / "phase2_rag" / "benchmark" / "benchmark.jsonl"
RESULTS = ROOT / "results"
NLI_MODEL = "cross-encoder/nli-deberta-v3-base"
INDEX_META = ROOT.parent / "phase2_rag" / "index" / "chunks_meta.jsonl"


def load_benchmark(path=BENCH):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def run_pipeline(rag, items, limit=None):
    records = []
    for it in items[:limit] if limit else items:
        out = rag.answer(it["question"], keep_text=True)
        records.append({**out, "qid": it["qid"], "type": it["type"], "answerable": it["answerable"],
                        "reference_answer": it["reference_answer"], "gold_paper": it["paper_id"],
                        "gold_chunk_ids": it["gold_chunk_ids"]})
        print(f"  {it['qid']} [{it['type']:7s}] refused={out['refused']!s:5s} cites={len(out['citations'])} "
              f"| {out['answer'][:70]!r}", flush=True)
    return records


def mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else float("nan")


# ----------------------------------------------------------------------------- metrics
def refusal_metrics(records):
    ans = [r for r in records if r["answerable"]]
    oos = [r for r in records if not r["answerable"]]
    return {"oos_refusal_rate": mean(r["refused"] for r in oos), "false_refusal_rate": mean(r["refused"] for r in ans),
            "n_oos": len(oos), "n_answerable": len(ans),
            "refusal_reasons": dict(Counter(r["refusal_reason"] for r in records if r["refused"]))}


def format_metrics(records):
    answered = [r for r in records if not r["refused"]]
    return {"n_answered": len(answered),
            "any_citation_rate": mean(len(r["citations"]) > 0 for r in answered),
            "full_coverage_rate": mean(r["citation_coverage"] >= 0.999 for r in answered),
            "mean_sentence_coverage": mean(r["citation_coverage"] for r in answered)}


def citation_metrics(records, chunk_meta):
    """chunk_meta: chunk_id -> chunk record (to look up the gold sections)."""
    answered = [r for r in records if not r["refused"] and r["answerable"]]
    total = valid = paper_ok = section_ok = 0
    cites_gold_paper = []
    for r in answered:
        gold_pairs = {(chunk_meta[g]["paper_id"], chunk_meta[g]["section"]) for g in r["gold_chunk_ids"] if g in chunk_meta}
        cited = [(m.group(1), m.group(2)) for m in CITE_RE.finditer(r["answer"])]
        valid_set = {tuple(c.strip("[]").split(", ")) for c in r["valid_citations"]}
        for pair in cited:
            total += 1
            valid += pair in valid_set
            paper_ok += pair[0] == r["gold_paper"]
            section_ok += pair in gold_pairs
        cites_gold_paper.append(any(p == r["gold_paper"] for p, _ in cited))
    return {"n_citations": total,
            "validity": valid / total if total else float("nan"),
            "paper_correct": paper_ok / total if total else float("nan"),
            "section_correct": section_ok / total if total else float("nan"),
            "answers_citing_gold_paper": mean(cites_gold_paper)}


def answer_sentences(answer):
    """Sentences of an answer with the citations removed; very short fragments are ignored."""
    clean = CITE_RE.sub("", answer)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.split()) >= 4]


def premise_windows(text, hypothesis, size=3, top=2):
    """The `top` windows of `size` consecutive sentences of a chunk that share most words with the hypothesis."""
    sents = split_sentences(text)
    if len(sents) <= size:
        return [text]
    hw = words(hypothesis)
    wins = [" ".join(sents[i:i + size]) for i in range(len(sents) - size + 1)]
    return sorted(wins, key=lambda w: len(hw & words(w)) / max(1, len(hw)), reverse=True)[:top]


def faithfulness(records, entail_fn, threshold=0.5, windows=True):
    """Per answered answerable question: share of answer sentences supported (entailment >= threshold) by the retrieved
    text. entail_fn(premises, hypothesis) -> list of entailment probabilities."""
    per_question = {}
    for r in records:
        if r["refused"] or not r["answerable"]:
            continue
        sents = answer_sentences(r["answer"])
        texts = [h["text"] for h in r["hits"] if "text" in h]
        if not sents or not texts:
            continue
        supported = []
        for s in sents:
            premises = [w for t in texts for w in (premise_windows(t, s) if windows else [t])]
            supported.append(max(entail_fn(premises, s)) >= threshold)
        per_question[r["qid"]] = mean(supported)
    vals = list(per_question.values())
    return {"faithfulness": mean(vals), "unsupported_rate": 1 - mean(vals) if vals else float("nan"),
            "n": len(vals), "per_question": per_question}


def lexical_support(records):
    """Share of the answer's content words that occur in the retrieved chunks (cheap, NLI-free sanity check)."""
    vals = []
    for r in records:
        if r["refused"] or not r["answerable"]:
            continue
        aw = words(CITE_RE.sub("", r["answer"]))
        ctx = set().union(*[words(h["text"]) for h in r["hits"] if "text" in h]) if r["hits"] else set()
        if aw:
            vals.append(len(aw & ctx) / len(aw))
    return mean(vals)


def cited_claims(answer):
    """[(sentence without its citations, [(paper, section), ...])] for every sentence that carries a citation."""
    out = []
    for s in split_sentences(answer):
        cites = [(m.group(1), m.group(2)) for m in CITE_RE.finditer(s)]
        text = CITE_RE.sub("", s).strip().rstrip(" .")
        if cites and len(text.split()) >= 4:
            out.append((text, cites))
    return out


def verify_claims(answer, hits, entail_fn, threshold=0.5):
    """Claim-level citation verification: each cited sentence is checked (NLI) against the passage(s) it cites -
    a sentence whose citation points at a passage that does not support it is flagged.
    hits: retrieved chunks with "cite" and "text". -> [{sentence, cites, supported, score}]"""
    by_cite = defaultdict(list)
    for h in hits:
        if "text" in h and h.get("cite"):
            by_cite[h["cite"]].append(h["text"])
    out = []
    for sent, cites in cited_claims(answer):
        labels = [f"[{p}, {s}]" for p, s in cites]
        premises = [w for lab in labels for t in by_cite.get(lab, []) for w in premise_windows(t, sent)]
        score = max(entail_fn(premises, sent)) if premises else 0.0
        out.append({"sentence": sent, "cites": labels, "supported": score >= threshold, "score": round(float(score), 3)})
    return out


def citation_support(records, entail_fn, threshold=0.5):
    """Share of cited sentences (answered, answerable questions) that the cited passage supports."""
    total = supported = 0
    per_question = {}
    for r in records:
        if r["refused"] or not r["answerable"]:
            continue
        claims = verify_claims(r["answer"], r["hits"], entail_fn, threshold)
        if claims:
            per_question[r["qid"]] = mean(c["supported"] for c in claims)
            total += len(claims)
            supported += sum(c["supported"] for c in claims)
    return {"rate": supported / total if total else float("nan"), "n_claims": total, "per_question": per_question}


def make_nli(device=None, model_name=NLI_MODEL):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    ent = next(i for i, l in model.config.id2label.items() if l.lower().startswith("entail"))

    def entail(premises, hypothesis):
        enc = tok(premises, [hypothesis] * len(premises), truncation="only_first", max_length=512,
                  padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            return torch.softmax(model(**enc).logits, dim=-1)[:, ent].tolist()

    return entail


def quality_metrics(records, bertscore=False):
    answered = [r for r in records if not r["refused"] and r["answerable"]]
    if not answered:
        return {"rougeL": float("nan"), "n": 0}
    from rouge_score import rouge_scorer

    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    clean = [CITE_RE.sub("", r["answer"]) for r in answered]
    out = {"rougeL": mean(sc.score(r["reference_answer"], c)["rougeL"].fmeasure for r, c in zip(answered, clean)),
           "n": len(answered)}
    if bertscore:
        from bert_score import score as bs
        _, _, f1 = bs(clean, [r["reference_answer"] for r in answered], model_type="distilbert-base-uncased", verbose=False)
        out["bertscore_f1"] = float(f1.mean())
    return out


def failure_cases(records, faith, limit=3):
    """Concrete cases for the error analysis."""
    cases = {
        "answerable but refused (false refusal)": [r for r in records if r["answerable"] and r["refused"]],
        "out-of-scope but answered (hallucination)": [r for r in records if not r["answerable"] and not r["refused"]],
        "answer with invalid citations": [r for r in records if r["invalid_citations"]],
        "least faithful answers": sorted((r for r in records if r["qid"] in faith["per_question"]),
                                         key=lambda r: faith["per_question"][r["qid"]])[:limit],
    }
    for title, rs in cases.items():
        print(f"\n  {title}: {len(rs)}")
        for r in rs[:limit]:
            print(f"    {r['qid']} [{r['type']}] best score {r['best_score']:.2f} | {r['question'][:80]}\n"
                  f"       -> {r['answer'][:160]!r}")


def summarize_all(records, chunk_meta, entail_fn=None, bertscore=False):
    faith = faithfulness(records, entail_fn) if entail_fn else {"faithfulness": float("nan"), "n": 0, "per_question": {}}
    return {"refusal": refusal_metrics(records), "format": format_metrics(records),
            "citations": citation_metrics(records, chunk_meta), "faithfulness": faith,
            "citation_support": citation_support(records, entail_fn) if entail_fn else {"rate": float("nan"), "n_claims": 0, "per_question": {}},
            "lexical_support": lexical_support(records), "quality": quality_metrics(records, bertscore)}


def print_summary(tag, s):
    r, f, c, fa, q = s["refusal"], s["format"], s["citations"], s["faithfulness"], s["quality"]
    print(f"\n==== {tag} ====")
    print(f"Refusal       out-of-scope refused {r['oos_refusal_rate']:.0%} (n={r['n_oos']}) | false refusals {r['false_refusal_rate']:.0%} "
          f"(n={r['n_answerable']}) | reasons {r['refusal_reasons']}")
    print(f"Format        answered {f['n_answered']} | >=1 citation {f['any_citation_rate']:.0%} | every sentence cited "
          f"{f['full_coverage_rate']:.0%} | mean sentence coverage {f['mean_sentence_coverage']:.2f}")
    print(f"Citations     n={c['n_citations']} | valid {c['validity']:.0%} | paper correct {c['paper_correct']:.0%} | "
          f"section correct {c['section_correct']:.0%} | answers citing the gold paper {c['answers_citing_gold_paper']:.0%}")
    cs = s["citation_support"]
    print(f"Verification  cited sentences supported by the CITED passage (NLI): {cs['rate']:.0%} of {cs['n_claims']} claims")
    print(f"Faithfulness  {fa['faithfulness']:.2f} (n={fa['n']}) | lexical support {s['lexical_support']:.2f} | ROUGE-L {q['rougeL']:.3f}"
          + (f" | BERTScore-F1 {q['bertscore_f1']:.3f}" if "bertscore_f1" in q else ""))


def load_chunk_meta(path=INDEX_META):
    return {c["chunk_id"]: c for c in (json.loads(l) for l in open(path, encoding="utf-8"))}


def rescore(tag, chunk_meta, entail_fn, bertscore=False):
    """Recompute the summary of a saved run (no LLM needed) and store it back."""
    path = RESULTS / f"gen_{tag}.json"
    data = json.loads(path.read_text())
    data["summary"] = summarize_all(data["records"], chunk_meta, entail_fn, bertscore)
    path.write_text(json.dumps(data, indent=1, default=float))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="base")
    ap.add_argument("--adapter")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--tau", type=float, default=0.66)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--sections", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--bertscore", action="store_true")
    ap.add_argument("--load-4bit", action="store_true", help="load the base model in 4-bit NF4 (as during QLoRA training)")
    ap.add_argument("--no-nli", action="store_true", help="skip the faithfulness model")
    ap.add_argument("--nli-model", default=NLI_MODEL)
    ap.add_argument("--rescore", action="store_true", help="recompute metrics from the saved answers of --tag")
    args = ap.parse_args()
    if args.rescore:
        data = rescore(args.tag, load_chunk_meta(), None if args.no_nli else make_nli(model_name=args.nli_model), args.bertscore)
        print_summary(args.tag, data["summary"])
        failure_cases(data["records"], data["summary"]["faithfulness"])
        return

    items = load_benchmark()
    retriever = Retriever.load()
    rag = RAGPipeline(retriever, load_llm(args.model, args.adapter, load_in_4bit=args.load_4bit), k=args.k, tau=args.tau, use_sections=args.sections)
    print(f"{len(items)} benchmark questions | tau {args.tau} | k {args.k} | adapter {args.adapter}")
    records = run_pipeline(rag, items, args.limit)
    summary = summarize_all(records, retriever.by_id, None if args.no_nli else make_nli(model_name=args.nli_model), args.bertscore)
    print_summary(args.tag, summary)
    failure_cases(records, summary["faithfulness"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"gen_{args.tag}.json").write_text(json.dumps(
        {"tag": args.tag, "adapter": args.adapter, "tau": args.tau, "k": args.k, "summary": summary, "records": records},
        indent=1, default=float))
    print(f"\nsaved {RESULTS / f'gen_{args.tag}.json'}")


if __name__ == "__main__":
    main()
