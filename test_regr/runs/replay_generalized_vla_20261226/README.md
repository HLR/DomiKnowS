# VLABench visual reference replay

Both modes accepted all 4,500 unique references across 45 tasks. Every recorded field matched the respective baseline. The modes agreed on every episode after excluding the mode label.

| CPU run | Worker PID | Archived | Rerun | Changed records |
|---|---:|---:|---:|---:|
| [Standalone](standalone.log) | 29380 | 4,500 | 4,500 | 0 |
| [Joint](joint.log) | 7012 | 4,500 | 4,500 | 0 |

The two runs use the benchmark-compatible profile, the default visual observations and the scene-corrected density references. No instrument readings, safety replacements or training are involved. A pass means the supplied reference reaches EOS under the decoding policy. It does not measure learned planning or simulator execution.

[Comparison](comparison.json) checks each mode against the corresponding archived [standalone](../replay_document_bindings_20261225/bench-standalone.jsonl) or [joint](../replay_document_bindings_20261225/bench-joint.jsonl) records. It requires the same 4,500 unique episode IDs as the [current input audit](inputs.json) and checks every recorded field. The cross-mode comparison ignores only the mode label. [Differences](differences.json) records changed fields. The archive has no individual plan hashes, so only the current inputs have operation-sequence fingerprints.

## What the replay exercises

None of the 4,500 visual planner contexts supplied a physics_selection, poker_selection or research block. Visual QA leaves property selection to vision. Poker lacks observed faces and order. The research checks require their own profile. The visual replay therefore measures compatibility with the reference plans and cannot establish that the three generalized rules reject the same incorrect answers.

The [supplemental comparison](differential.json) runs the old knowledge modules from commit a8ec683bd7edd87ee9c63f4e2a16b73f9654ab99 and the working-tree modules with the same current compiler and adapters. These are direct rule checks, separate from the two visual runs.

| Cases | Checks | Differences |
|---|---:|---:|
| 100 metadata-assisted Hold’em deals with every card placed, then each card omitted in turn | 800 | 0 |
| Every button in 600 metadata-assisted physics questions, including unknown measurements | 1,800 | 0 |
| All combinations of true, false and unknown results on three evidence rows, comparing overall admission | 27 | 0 |

## Reproduce from the repository root in PowerShell

Use a fresh output directory with copies of the three scripts to preserve this run.

```powershell
$d = 'replay_generalized_vla_repeat'
New-Item -ItemType Directory -Path $d -ErrorAction Stop
Copy-Item replay_generalized_vla_20261226/*.py -Destination $d
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -u -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile benchmark-compatible
}
.venv/Scripts/python.exe -m "$d.inputs"
.venv/Scripts/python.exe "$d/compare.py"
.venv/Scripts/python.exe -m "$d.differential"
```
