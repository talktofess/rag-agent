# Eval progression

| run | config | retrieval_hit_rate | context_precision | refusal_accuracy | citation_coverage | faithfulness | answer_correctness |
|---|---|---|---|---|---|---|---|
| agent-f8ad21f17edf | hybrid=True,rerank=True,chunk=fixed,agent=True | 1.000 | 0.250 | 0.900 | 1.000 | — | — |
| by_section-12918fd2b | hybrid=True,rerank=True,chunk=by_section,agent=False | 1.000 | 0.250 | 0.900 | 1.000 | — | — |
| hybrid-10d2356c47a2 | hybrid=True,rerank=False,chunk=fixed,agent=False | 1.000 | 0.250 | 0.900 | 1.000 | — | — |
| naive-531731859965 | hybrid=False,rerank=False,chunk=fixed,agent=False | 1.000 | 0.250 | 0.900 | 1.000 | — | — |
| reranked-7d2c5a65333 | hybrid=True,rerank=True,chunk=fixed,agent=False | 1.000 | 0.250 | 0.900 | 1.000 | — | — |
