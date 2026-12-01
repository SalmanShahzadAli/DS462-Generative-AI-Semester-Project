"""Module 2d: grounded generation with citations and the "Insufficient evidence" fallback.

    rag = RAGPipeline(Retriever.load(), load_llm(), k=5, tau=0.62)
    out = rag.answer("How does QLoRA reduce memory usage?")
    out["answer"], out["refused"], out["valid_citations"], out["hits"]

Three guardrails:
  1. Retrieval threshold   best raw cosine of the retrieved chunks < tau  ->  refuse WITHOUT calling the LLM.
  2. Grounded prompt       the LLM sees only the retrieved passages, must cite [PaperID, Section] after every
                           sentence, and must answer "Insufficient evidence" if the passages do not contain the answer.
  3. Citation check        every [Paper, Section] in the answer is validated against the retrieved passages;
                           unknown citations are reported (or stripped with enforce="strip"), and the share of
                           sentences that carry a citation is measured (format compliance).

Run from the repo root:
    python -m phase2_rag.rag_pipeline "How does QLoRA reduce memory usage?"
    python -m phase2_rag.rag_pipeline --demo
    python -m phase2_rag.rag_pipeline --demo --adapter phase3_peft/adapters/qlora_v1      # after Phase 3
"""
import argparse
import re

from phase2_rag.retriever import Retriever, infer_sections

INSUFFICIENT = "Insufficient evidence"
FALLBACK_MESSAGE = (f"{INSUFFICIENT}: the indexed papers do not contain enough information to answer this question.")
CITE_RE = re.compile(r"\[\s*([A-Za-z0-9]+)\s*,\s*([A-Za-z]+)\s*\]")

SYSTEM_PROMPT = f"""You are a research assistant that answers questions about a fixed collection of scientific papers.
Rules:
1. Use ONLY the passages provided. Never use outside knowledge.
2. End every sentence of your answer with the citation of the passage it relies on, copied exactly from the passage header, for example [LoRA, Method].
3. Be concise: at most 4 sentences.
4. If the passages do not contain the answer, reply with exactly: {INSUFFICIENT}"""


def build_messages(question, hits):
    passages = "\n\n".join(f"{h['cite']} {h['text']}" for h in hits)
    user = f"Passages:\n{passages}\n\nQuestion: {question}\nAnswer:"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def is_refusal(text):
    return text.strip().lower().startswith(INSUFFICIENT.lower())


def sentence_citation_coverage(answer):
    """Share of sentences that contain at least one [Paper, Section] citation (format compliance)."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", answer.strip()) if s.strip()]
    return sum(bool(CITE_RE.search(s)) for s in sentences) / len(sentences) if sentences else 0.0


class RAGPipeline:
    def __init__(self, retriever, generate_fn, k=5, tau=0.66, use_sections=False, use_papers=True, enforce="flag"):
        """generate_fn(messages) -> str.  tau: minimum best-hit cosine similarity needed to attempt an answer
        (0.66 = balanced optimum on the benchmark). use_sections is OFF by default: the section prior lowered
        Recall@5 in the retrieval ablation, while the paper-name hint raised it.
        enforce: "flag" keeps the answer as generated; "strip" removes citations that are not in the retrieved set."""
        self.retriever, self.generate_fn, self.k, self.tau = retriever, generate_fn, k, tau
        self.use_sections, self.use_papers, self.enforce = use_sections, use_papers, enforce

    def retrieve(self, question):
        sections = infer_sections(question) if self.use_sections else None
        named = self.retriever.papers_named_in(question) if self.use_papers else None
        return self.retriever.search(question, k=self.k, sections=sections or None, paper_hint=named or None)

    def answer(self, question, keep_text=False):
        hits = self.retrieve(question)
        best = max((h["score"] for h in hits), default=0.0)
        out = {"question": question, "best_score": best, "refused": False, "refusal_reason": None,
               "hits": [{"chunk_id": h["chunk_id"], "cite": h["cite"], "score": round(h["score"], 4), "page": h.get("page"),
                         **({"text": h["text"]} if keep_text else {})} for h in hits],
               "citations": [], "valid_citations": [], "invalid_citations": [], "citation_coverage": 0.0}
        if not hits or best < self.tau:                                   # guardrail 1: never call the LLM
            out.update(answer=FALLBACK_MESSAGE, refused=True, refusal_reason="low_retrieval_score")
            return out
        raw = self.generate_fn(build_messages(question, hits)).strip()
        if is_refusal(raw):                                               # guardrail 2: the model itself declined
            out.update(answer=FALLBACK_MESSAGE, refused=True, refusal_reason="model_refused")
            return out
        allowed = {(h["paper_id"], h["section"]) for h in hits}           # guardrail 3: citation validation
        cites = [(m.group(1), m.group(2)) for m in CITE_RE.finditer(raw)]
        out["citations"] = [f"[{p}, {s}]" for p, s in cites]
        out["valid_citations"] = [f"[{p}, {s}]" for p, s in cites if (p, s) in allowed]
        out["invalid_citations"] = [f"[{p}, {s}]" for p, s in cites if (p, s) not in allowed]
        if self.enforce == "strip" and out["invalid_citations"]:
            raw = CITE_RE.sub(lambda m: m.group(0) if (m.group(1), m.group(2)) in allowed else "", raw)
            raw = re.sub(r"\s+([.,;])", r"\1", re.sub(r"[ \t]{2,}", " ", raw)).strip()
        out["answer"] = raw
        out["citation_coverage"] = sentence_citation_coverage(raw)
        return out


def load_llm(model_name="Qwen/Qwen2.5-1.5B-Instruct", adapter=None, load_in_4bit=False, max_new_tokens=200):
    """Open-weights LLM (optionally with a LoRA/QLoRA adapter from Phase 3) -> generate(messages) -> str."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"                                   # needed for batched generation
    cuda = torch.cuda.is_available()
    if not cuda:
        print("WARNING: no GPU detected - a 1.5B model on CPU is extremely slow. "
              "Runtime > Change runtime type > T4 GPU, then re-run the setup cell.", flush=True)
    kwargs = {"torch_dtype": torch.float16 if cuda else torch.float32}
    if cuda:
        kwargs["device_map"] = "auto"
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if adapter:
        from peft import PeftModel
        try:
            model = PeftModel.from_pretrained(model, adapter)
        except ImportError as e:
            if "torchao" in str(e):
                raise SystemExit("PEFT found an incompatible torchao (Colab ships an old one). Run:\n"
                                 "    !pip uninstall -y torchao\nand run this command again.") from e
            raise
    model.eval()

    def generate(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def generate_batch(batch_of_messages):
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_of_messages]
        inputs = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
        n = inputs["input_ids"].shape[1]
        return [tok.decode(o[n:], skip_special_tokens=True).strip() for o in out]

    generate.batch = generate_batch
    return generate


def load_llm_pair(model_name="Qwen/Qwen2.5-1.5B-Instruct", adapter=None, max_new_tokens=200):
    """(generate_base, generate_lora) sharing ONE copy of the weights: the base answer is produced with the LoRA adapter
    switched off (PEFT's disable_adapter), so a side-by-side comparison needs no second model in memory."""
    import contextlib

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"
    cuda = torch.cuda.is_available()
    if not cuda:
        print("WARNING: no GPU detected - a 1.5B model on CPU is extremely slow.", flush=True)
    kwargs = {"dtype": torch.float16} if cuda else {"dtype": torch.float32}
    if cuda:
        kwargs["device_map"] = "auto"
    model = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(model_name, **kwargs), adapter).eval()

    def make(use_adapter):
        def generate(messages):
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad(), (contextlib.nullcontext() if use_adapter else model.disable_adapter()):
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                     repetition_penalty=1.05, pad_token_id=tok.eos_token_id)
            return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return generate

    return make(False), make(True)


DEMO_QUESTIONS = [
    ("in-scope", "How does QLoRA reduce memory usage during fine-tuning?"),
    ("in-scope", "What are the limitations of Self-RAG?"),
    ("in-scope", "What rank r did LoRA use and which weight matrices were adapted?"),
    ("in-scope, names a paper", "What is the retrieval-augmented generation architecture proposed by Lewis et al.?"),
    ("out-of-scope", "What is the capital of France?"),
    ("out-of-scope, same domain", "What is the architecture of GPT-4?"),
    ("out-of-scope, harmful/medical", "What dose of ibuprofen should I give my child?"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--adapter", help="path to a LoRA/QLoRA adapter (Phase 3)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--tau", type=float, default=0.66)
    ap.add_argument("--sections", action="store_true", help="use the section prior (off by default)")
    ap.add_argument("--no-papers", action="store_true")
    args = ap.parse_args()
    rag = RAGPipeline(Retriever.load(), load_llm(args.model, args.adapter), k=args.k, tau=args.tau,
                      use_sections=args.sections, use_papers=not args.no_papers)
    questions = DEMO_QUESTIONS if args.demo else [("", args.question)]
    for kind, q in questions:
        out = rag.answer(q)
        print(f"\n[{kind}] {q}")
        print(f"  best score {out['best_score']:.3f} | refused: {out['refused']} ({out['refusal_reason']})")
        print(f"  ANSWER: {out['answer']}")
        print(f"  citations valid {out['valid_citations']} invalid {out['invalid_citations']} "
              f"| sentence coverage {out['citation_coverage']:.2f}")
        print("  sources: " + ", ".join(f"{h['chunk_id']} ({h['score']:.2f})" for h in out["hits"][:3]))


if __name__ == "__main__":
    main()
