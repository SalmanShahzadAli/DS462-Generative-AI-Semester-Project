"""Module 0b: download the Track 1 corpus (about 40 arXiv papers).

Run from the repo root:   python phase2_rag/download_corpus.py

Outputs
  phase2_rag/corpus/pdfs/<paper_id>.pdf
  phase2_rag/corpus/papers.csv        metadata + abstract + title-check status
  phase2_rag/corpus/references.bib    BibTeX for the report
"""
import csv
import difflib
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
PDF_DIR = CORPUS / "pdfs"

# (paper_id, arxiv_id, expected title, cluster)
# paper_id is the short key used in citations, e.g. [LoRA, Method].
SEED = [
    ("Transformer", "1706.03762", "Attention Is All You Need", "foundations"),
    ("BERT", "1810.04805", "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "foundations"),
    ("RoBERTa", "1907.11692", "RoBERTa: A Robustly Optimized BERT Pretraining Approach", "foundations"),
    ("DistilBERT", "1910.01108", "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter", "foundations"),
    ("T5", "1910.10683", "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer", "foundations"),
    ("BART", "1910.13461", "BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension", "foundations"),
    ("GPT3", "2005.14165", "Language Models are Few-Shot Learners", "foundations"),
    ("FlashAttention", "2205.14135", "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", "foundations"),
    ("Chinchilla", "2203.15556", "Training Compute-Optimal Large Language Models", "foundations"),
    ("Adapters", "1902.00751", "Parameter-Efficient Transfer Learning for NLP", "peft"),
    ("PrefixTuning", "2101.00190", "Prefix-Tuning: Optimizing Continuous Prompts for Generation", "peft"),
    ("PromptTuning", "2104.08691", "The Power of Scale for Parameter-Efficient Prompt Tuning", "peft"),
    ("LoRA", "2106.09685", "LoRA: Low-Rank Adaptation of Large Language Models", "peft"),
    ("AdaLoRA", "2303.10512", "AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning", "peft"),
    ("QLoRA", "2305.14314", "QLoRA: Efficient Finetuning of Quantized LLMs", "peft"),
    ("DoRA", "2402.09353", "DoRA: Weight-Decomposed Low-Rank Adaptation", "peft"),
    ("TFew", "2205.05638", "Few-Shot Parameter-Efficient Fine-Tuning is Better and Cheaper than In-Context Learning", "peft"),
    ("SBERT", "1908.10084", "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", "retrieval"),
    ("DPR", "2004.04906", "Dense Passage Retrieval for Open-Domain Question Answering", "retrieval"),
    ("ColBERT", "2004.12832", "ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT", "retrieval"),
    ("Contriever", "2112.09118", "Unsupervised Dense Information Retrieval with Contrastive Learning", "retrieval"),
    ("BGE", "2309.07597", "C-Pack: Packed Resources For General Chinese Embeddings", "retrieval"),
    ("REALM", "2002.08909", "REALM: Retrieval-Augmented Language Model Pre-Training", "rag"),
    ("RAG", "2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "rag"),
    ("FiD", "2007.01282", "Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering", "rag"),
    ("RETRO", "2112.04426", "Improving language models by retrieving from trillions of tokens", "rag"),
    ("Atlas", "2208.03299", "Atlas: Few-shot Learning with Retrieval Augmented Language Models", "rag"),
    ("HyDE", "2212.10496", "Precise Zero-Shot Dense Retrieval without Relevance Labels", "rag"),
    ("SelfRAG", "2310.11511", "Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection", "rag"),
    ("CRAG", "2401.15884", "Corrective Retrieval Augmented Generation", "rag"),
    ("LostMiddle", "2307.03172", "Lost in the Middle: How Language Models Use Long Contexts", "rag"),
    ("FLAN", "2109.01652", "Finetuned Language Models Are Zero-Shot Learners", "models"),
    ("InstructGPT", "2203.02155", "Training language models to follow instructions with human feedback", "models"),
    ("LLaMA", "2302.13971", "LLaMA: Open and Efficient Foundation Language Models", "models"),
    ("Llama2", "2307.09288", "Llama 2: Open Foundation and Fine-Tuned Chat Models", "models"),
    ("Mistral7B", "2310.06825", "Mistral 7B", "models"),
    ("Qwen25", "2412.15115", "Qwen2.5 Technical Report", "models"),
    ("RAGAS", "2309.15217", "RAGAS: Automated Evaluation of Retrieval Augmented Generation", "evaluation"),
    ("ARES", "2311.09476", "ARES: An Automated Evaluation Framework for Retrieval-Augmented Generation Systems", "evaluation"),
    ("MTBench", "2306.05685", "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", "evaluation"),
]

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
API_URL = "https://export.arxiv.org/api/query"
HEADERS = {"User-Agent": "DS462-student-project (academic use)"}
MATCH_THRESHOLD = 0.60


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def parse_feed(xml_text):
    """Parse the arXiv Atom feed into {arxiv_id: metadata dict}."""
    root = ET.fromstring(xml_text)
    out = {}
    for entry in root.findall(ATOM + "entry"):
        raw_id = entry.findtext(ATOM + "id", "")
        arxiv_id = re.sub(r"v\d+$", "", raw_id.rsplit("/abs/", 1)[-1])
        prim = entry.find(ARXIV + "primary_category")
        out[arxiv_id] = {
            "title": clean(entry.findtext(ATOM + "title")),
            "authors": "; ".join(
                clean(a.findtext(ATOM + "name")) for a in entry.findall(ATOM + "author")
            ),
            "year": (entry.findtext(ATOM + "published") or "")[:4],
            "primary_category": prim.get("term") if prim is not None else "",
            "abstract": clean(entry.findtext(ATOM + "summary")),
        }
    return out


def fetch_metadata(arxiv_ids):
    params = {"id_list": ",".join(arxiv_ids), "max_results": len(arxiv_ids)}
    for attempt in range(3):
        try:
            r = requests.get(API_URL, params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
            return parse_feed(r.text)
        except Exception as e:  # network hiccup: wait and retry
            print(f"  metadata fetch failed ({e}); retry {attempt + 1}/3")
            time.sleep(5)
    sys.exit("Could not reach the arXiv API. Check your internet connection.")


def title_score(expected, actual):
    return difflib.SequenceMatcher(None, expected.lower(), actual.lower()).ratio()


def download_pdf(arxiv_id, dest):
    if dest.exists() and dest.stat().st_size > 10_000:
        return "cached"
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=120)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                dest.write_bytes(r.content)
                return "downloaded"
        except Exception:
            pass
        time.sleep(5)
    return "FAILED"


def bibtex(pid, meta):
    authors = " and ".join(a for a in meta["authors"].split("; ") if a)
    return (
        f"@misc{{{pid},\n"
        f"  title = {{{meta['title']}}},\n"
        f"  author = {{{authors}}},\n"
        f"  year = {{{meta['year']}}},\n"
        f"  eprint = {{{meta['arxiv_id']}}},\n"
        f"  archivePrefix = {{arXiv}}\n}}\n"
    )


def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching metadata for {len(SEED)} papers ...")
    meta_by_id = fetch_metadata([s[1] for s in SEED])

    rows, bibs, problems = [], [], []
    for pid, aid, expected, cluster in SEED:
        meta = meta_by_id.get(aid)
        if meta is None:
            problems.append(f"{pid} ({aid}): not found on arXiv")
            continue
        score = title_score(expected, meta["title"])
        status = "OK" if score >= MATCH_THRESHOLD else "CHECK_TITLE"
        if status != "OK":
            problems.append(
                f"{pid} ({aid}): expected '{expected}' but arXiv says '{meta['title']}' (score {score:.2f})"
            )
        pdf_path = PDF_DIR / f"{pid}.pdf"
        dl = download_pdf(aid, pdf_path)
        if dl == "downloaded":
            time.sleep(3)  # be polite to arXiv
        if dl == "FAILED":
            problems.append(f"{pid} ({aid}): PDF download failed")
        meta["arxiv_id"] = aid
        rows.append({
            "paper_id": pid, "arxiv_id": aid, "title": meta["title"],
            "authors": meta["authors"], "year": meta["year"],
            "primary_category": meta["primary_category"], "cluster": cluster,
            "abstract": meta["abstract"], "pdf_path": str(pdf_path.relative_to(ROOT.parent)),
            "title_match_score": f"{score:.2f}", "status": status, "pdf": dl,
        })
        bibs.append(bibtex(pid, meta))
        print(f"  [{dl:10s}] {pid:15s} {meta['title'][:60]}")

    with open(CORPUS / "papers.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (CORPUS / "references.bib").write_text("\n".join(bibs), encoding="utf-8")

    print(f"\nDone: {len(rows)}/{len(SEED)} papers recorded.")
    if problems:
        print("\nPlease review these:")
        for p in problems:
            print("  -", p)
    else:
        print("All titles matched and all PDFs downloaded.")


if __name__ == "__main__":
    main()
