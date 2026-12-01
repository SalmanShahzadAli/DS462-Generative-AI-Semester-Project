| Group | Metric | Base LLM + RAG | QLoRA v1 | QLoRA v2 |
|---|---|---|---|---|
| Refusal | Out-of-scope questions refused | 90% | 100% | 100% |
| Refusal | False refusals on answerable questions | 3% | 22% | 22% |
| Format | Answers with at least one citation | 3% | 100% | 100% |
| Format | Answers with every sentence cited | 0% | 100% | 100% |
| Format | Mean sentence citation coverage | 0.01 | 1.00 | 1.00 |
| Citations | Citations that were actually retrieved | 100% | 100% | 100% |
| Citations | Cited paper = gold paper | 100% | 100% | 100% |
| Citations | Cited (paper, section) = gold | 0% | 67% | 71% |
| Citations | Answers citing the gold paper | 3% | 100% | 100% |
| Citations | Cited sentences supported by the cited passage (NLI) | n/a | 73% | 71% |
| Quality | Faithfulness (NLI, sentence level) | 0.58 | 0.68 | 0.71 |
| Quality | Lexical support | 0.81 | 0.86 | 0.87 |
| Quality | ROUGE-L against the reference | 0.43 | 0.56 | 0.54 |