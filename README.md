# DS462 Generative AI with LLMs: Academic Research Copilot (Track 1)

A question-answering assistant over **40 open-access arXiv papers** about adapting and grounding language models. It answers only from the papers, cites the paper and section of every sentence as `[PaperID, Section]`, and replies `Insufficient evidence` when the papers do not contain the answer.

**Team:** Muhammad Salman Shahzad (2023504), Syed Murtaza Salman (2023694), Muhammad Ashir Siddiqui (2023385)
GIK Institute of Engineering Sciences and Technology, Faculty of Computer Science and Engineering. Course: DS462 Generative AI with LLMs, semester project.

## What the project contains

| Phase | Folder | What it does |
| --- | --- | --- |
| 1. Foundations | `phase1_transformers/` | Three Transformers written from scratch in PyTorch: an encoder classifier (abstract topic NLP/CV/ML), a decoder language model, and an encoder-decoder (abstract to TL;DR). Shared blocks: sinusoidal positional encoding, scaled dot-product multi-head attention, feed-forward network, residual + LayerNorm, padding and causal masks. |
| 2. Knowledge grounding | `phase2_rag/` | PDF parsing, section-aware chunking (200 words, 40 overlap, 1,934 chunks), BGE-small embeddings in a FAISS index, top-5 retrieval, a similarity threshold (0.66) that refuses before the LLM is called, a citation-enforcing prompt, and a 46-question benchmark. |
| 3. Model adaptation | `phase3_peft/` | QLoRA fine-tuning of Qwen2.5-1.5B-Instruct (4-bit NF4, r = 16, alpha = 32, 1.18% trainable parameters) on a curated instruction dataset; two adapters (`qlora_v1`, `qlora_v2`). |
| Evaluation | `evaluation/` | Retrieval metrics (Recall@k, MRR), generation metrics, Base RAG vs QLoRA RAG comparison tables, and a refusal root-cause diagnosis. |
| Demo | `demo/` | Gradio app with side-by-side Base vs QLoRA comparison, retrieved sources, and a claim-by-claim citation check. |
| Report | `report/` | IEEE-format report (LaTeX source, figures and compiled PDF). |

## Main results (46-question benchmark, same retrieval and threshold for all systems)

| Metric | Base + RAG | QLoRA v1 | QLoRA v2 (final) |
| --- | --- | --- | --- |
| Out-of-scope questions refused | 90% | 100% | 100% |
| False refusals on answerable questions | 3% | 22% | 22% |
| Answers with every sentence cited | 0% | 100% | 100% |
| Cited (paper, section) = gold evidence | 0% | 67% | 71% |
| Cited sentences supported by the cited passage (NLI) | n/a | 73% | 71% |
| Faithfulness (NLI) | 0.58 | 0.68 | 0.71 |
| ROUGE-L vs reference | 0.43 | 0.56 | 0.54 |

Fine-tuning fixed the citation format and out-of-scope refusal, but it also made the model more cautious: false refusals rose from 3% to 22%. The refusal diagnosis (`evaluation/results/refusal_diagnosis_*.json`) traces most of them to "Which method...?" questions that the training data never contained. With only 28 answered questions, v1 and v2 cannot be separated statistically. Details are in the report.

## Setup

Python 3.10 or newer. A GPU (Google Colab or Kaggle T4) is needed for Phase 3 training, the generation evaluation and the demo. Retrieval, chunking and most tests run on CPU.

```bash
git clone https://github.com/SalmanShahzadAli/DS462-Generative-AI-Semester-Project.git
cd DS462-Generative-AI-Semester-Project
pip install -r requirements.txt
```

On Kaggle or Colab, run this once per session before any GPU command (the preinstalled `torchao` breaks PEFT):

```bash
pip install -q -U transformers peft accelerate bitsandbytes sentence-transformers faiss-cpu pymupdf rouge-score bert-score gradio
pip uninstall -y torchao
```

All commands are run from the repository root.

## Reproduce

### Quick run (uses the files already in the repo)

```bash
# Ask a question with the QLoRA adapter (GPU)
python -m phase2_rag.rag_pipeline "How does QLoRA reduce memory usage?" --adapter phase3_peft/adapters/qlora_v2

# Launch the demo (prints a local and a public link; the cell or terminal keeps running)
python -m demo.app --adapter phase3_peft/adapters/qlora_v2 --share
```

### Phase 1: Transformers from scratch

```bash
python -m phase1_transformers.prepare_data            # abstracts for the classifier and language model
python -m phase1_transformers.prepare_tldr            # SciTLDR (add --with_titles for the augmented set)
python -m phase1_transformers.train_encoder
python -m phase1_transformers.train_decoder
python -m phase1_transformers.train_seq2seq                                           # v1
python -m phase1_transformers.train_seq2seq --data aug --tag v2 --epochs 60 --lr 1e-3 --dropout 0.1   # v2
```

Outputs (loss curves, sanity checks, results) are written to `phase1_transformers/outputs/`.

### Phase 2: RAG pipeline

```bash
python phase2_rag/download_corpus.py     # fetch the 40 papers
python -m phase2_rag.parse_pdfs          # PDFs to section-labelled paragraphs
python -m phase2_rag.chunking            # 200-word chunks, 40-word overlap
python -m phase2_rag.build_index         # BGE embeddings + FAISS index
python -m evaluation.eval_retrieval      # Recall@k, MRR, threshold sweep
```

The benchmark (`phase2_rag/benchmark/benchmark.jsonl`) is built with `python -m phase2_rag.benchmark` (draft, review, build) and is already included.

### Phase 3: QLoRA (GPU)

The instruction dataset (`phase3_peft/data/train.jsonl`, `train_aug.jsonl`, and the hand-verified `val.jsonl`) is included in the repository.

```bash
python -m phase3_peft.build_dataset --augment-unnamed                    # adds name-free question variants: writes train_aug.jsonl from train.jsonl
python -m phase3_peft.train_qlora --name qlora_v1                        # r=16, alpha=32, 3 epochs
python -m phase3_peft.train_qlora --name qlora_v2 --train-file train_aug.jsonl --epochs 2
```

Writes the adapter to `phase3_peft/adapters/<name>/`, the configuration and hyper-parameters to `phase3_peft/outputs/<name>_config.json`, and the loss curve to `phase3_peft/outputs/<name>_loss.png`.

### Evaluation: Base RAG vs QLoRA RAG (GPU)

```bash
python -m evaluation.eval_generation --tag base
python -m evaluation.eval_generation --tag lora_v1 --adapter phase3_peft/adapters/qlora_v1
python -m evaluation.eval_generation --tag lora_v2 --adapter phase3_peft/adapters/qlora_v2
python -m evaluation.compare --all base lora_v1 lora_v2                  # comparison_all.md / .png
python -m evaluation.diagnose_refusals --tag lora_v2 lora_v1 base        # refusal root causes
```

Add `--rescore` to `eval_generation` to recompute metrics from saved answers without a GPU. Results are in `evaluation/results/`.

## Tests

```bash
python -m phase1_transformers.test_blocks       # attention vs PyTorch reference, causal and padding invariance
python -m phase2_rag.test_chunking
python -m phase2_rag.test_retriever
python -m phase2_rag.test_rag_pipeline
python -m phase2_rag.test_benchmark
python -m phase3_peft.test_build_dataset
python -m phase3_peft.test_train_qlora
python -m evaluation.test_eval_retrieval
python -m evaluation.test_eval_generation
python -m evaluation.test_compare
python -m evaluation.test_diagnose_refusals
python -m demo.test_demo
```

## Settings used

| Item | Value |
| --- | --- |
| Embedding model | BAAI/bge-small-en-v1.5, exact FAISS index (inner product on normalised vectors) |
| Chunking | 200 words, 40-word overlap, never crosses a section, one chunk per abstract |
| Retrieval | top-5, paper-name hint (+0.05), Appendix chunks excluded |
| Refusal threshold | best cosine below 0.66 returns `Insufficient evidence` without calling the LLM |
| LLM | Qwen/Qwen2.5-1.5B-Instruct (greedy decoding) |
| QLoRA | 4-bit NF4 with double quantisation, fp16 compute, r = 16, alpha = 32, dropout 0.05, all seven linear projections, paged AdamW 8-bit, lr 2e-4, cosine schedule, effective batch 8, max length 2,304 |
| Seed | 42 |

## Limitations

The benchmark is small (46 questions; 28 answered by QLoRA), the named questions were drafted by an LLM and verified by hand, the threshold was tuned on the same benchmark, no confidence intervals are reported, and the training set was filtered automatically but only the validation split was reviewed by hand. See the report for the full discussion.

## References

The Annotated Transformer (Harvard NLP) and minGPT (Karpathy) guided the Phase 1 block layout. Full references are in the report.
