| Group | Metric | Base LLM + RAG | QLoRA LLM + RAG | Change |
|---|---|---|---|---|
| Refusal | Out-of-scope questions refused | 90% | 100% | +10 pts (better) |
| Refusal | False refusals on answerable questions | 3% | 22% | +19 pts (worse) |
| Format | Answers with at least one citation | 3% | 100% | +97 pts (better) |
| Format | Answers with every sentence cited | 0% | 100% | +100 pts (better) |
| Format | Mean sentence citation coverage | 0.01 | 1.00 | +0.99 (better) |
| Citations | Citations that were actually retrieved | 100% | 100% | +0 pts (=) |
| Citations | Cited paper = gold paper | 100% | 100% | +0 pts (=) |
| Citations | Cited (paper, section) = gold | 0% | 71% | +71 pts (better) |
| Citations | Answers citing the gold paper | 3% | 100% | +97 pts (better) |
| Quality | Faithfulness (NLI, sentence level) | 0.58 | 0.71 | +0.13 (better) |
| Quality | Lexical support | 0.81 | 0.87 | +0.05 (better) |
| Quality | ROUGE-L against the reference | 0.43 | 0.54 | +0.10 (better) |

Answered questions: base 36, QLoRA 28. Citation metrics are computed over 1 (base) and 31 (QLoRA) citations. Same 46 benchmark questions, same retrieval, same threshold.