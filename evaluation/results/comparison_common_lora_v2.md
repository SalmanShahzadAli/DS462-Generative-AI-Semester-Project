Questions answered by BOTH systems (n = 28):

| Metric | Base LLM + RAG | QLoRA LLM + RAG | Change |
|---|---|---|---|
| Faithfulness (NLI) | 0.62 | 0.71 | +0.10 |
| Lexical support | 0.82 | 0.87 | +0.04 |
| ROUGE-L | 0.47 | 0.54 | +0.07 |
| Answers with at least one citation | 0.04 | 1.00 | +0.96 |
| Answers with every sentence cited | 0.00 | 1.00 | +1.00 |

Refusals on answerable questions by question type (refused / total):

| Type | Base | QLoRA |
|---|---|---|
| named | 1 / 28 | 3 / 28 |
| unnamed | 0 / 8 | 5 / 8 |