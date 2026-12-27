# Reference replay after explicit relational bindings

All four result files match the archived 23 December baselines byte for byte. Across 9,876 replay decisions there were no changed IDs, verdicts, failure reasons or token positions. Standalone and joint decisions agree on every reference.

| Benchmark | Mode | Before | After | Regressions |
|---|---|---:|---:|---:|
| EAI | Standalone | 427/438 | 427/438 | 0 |
| EAI | Joint | 427/438 | 427/438 | 0 |
| VLABench | Standalone | 4,500/4,500 | 4,500/4,500 | 0 |
| VLABench | Joint | 4,500/4,500 | 4,500/4,500 | 0 |

Both EAI modes accepted 338 of 338 VirtualHome references and 89 of 100 BEHAVIOR references. The same 11 BEHAVIOR references failed at EOS on the final goal check. See [rejections](rejections.json) and [full comparison](summary.json).

## Compiler evidence

The 65 changed VLABench formulas and 27 safety rules matched compiled structure, free variables and 8,832 finite evaluations. The independent interpreter expected 5,916 passes and 2,916 rejections. Every rule had at least one of each. The safety checks were tested separately from benchmark-compatible reference replay.

The focused suite covered 324 distinct tests. 323 passed and one optional MuJoCo test skipped because dm_control was absent. All seven bounded language comparisons passed, including acceptance and next-token masks through seven tokens for small scenes. These checks do not prove equivalence for arbitrary domains or budgets.

[Methods, commands and scope](RUN.md) · [Per-rule checks](truth_checks.json) · [Record differences](differences.json)

