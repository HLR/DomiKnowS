# Native experiment archive

These are historical single-run comparisons. The paired CSVs preserve failures
and task identifiers. EAI symbolic goal scores and VLABench physical outcomes
measure different things. Validation examples participated in model selection.

| Runs | Reports and supporting tables |
| --- | --- |
| 27 | [Recovery](RECOVERY27_NATIVE_COMPARISON.md) and [failure audit](FAILURE_AUDIT27.md) |
| 28–29 | [Approach comparison](APPROACH28_NATIVE_COMPARISON.md), [audit](FAILURE_AUDIT28.md) and [follow-up](FAILURE_AUDIT29.md) |
| 30–32 | [Native comparison](NATIVE30_COMPARISON.md), [failure audit](FAILURE_AUDIT31.md) and [recovery verification](RECOVERY32.md) |
| 33–35 | [Run 33](NATIVE33_COMPARISON.md), [run 34](NATIVE34_COMPARISON.md) and [failure audit](FAILURE_AUDIT35.md) |
| 36 | [Joint EAI decision diagnostics](joint36.csv) for 350 training and 88 validation tasks |

Keep raw logs, checkpoints and replay inputs under `test_regr/runs/`.
To regenerate the run 31 search table from the local replay, run
`python test_regr/JointEmbodiedAgentInterface/export_search_audit.py test_regr/runs/audit31/replay.jsonl test_regr/runs/audit31/search31.csv`
from the repository root.
