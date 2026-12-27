# VLABench verification of seven shared declarations

The [inventory](inventory.json) covers **78 named declarations** across profiles. The seven replacements cover eight ordinal cases, 26 complex-task cases and four articulated goals. Names now identify the shared declaration, so deactivating one disables all its cases. The original task and profile guards still determine when it applies.

## Direct semantic comparisons

The [seven-rule comparison](semantic.json) uses the pre-refactor knowledge modules from local commit a8ec683bd7edd87ee9c63f4e2a16b73f9654ab99 and the working tree with the same compiler and test inputs. Each row counts one paired evaluation, even when it checks several rules or returns several tags.

| Input | Compared result | Cases | Changes |
|---|---|---:|---:|
| Groups of 1–8 members, ranks 1–8, both order directions, ties, an outsider and an optional property | Admitted tags | 512 | 0 |
| Four articulated requirements, each true, false or unknown | Combined goal verdict | 81 | 0 |
| Picks, places, pushes and pours over partial histories, including repeats and incorrect destinations | Rejected requirement families | 8,048 | 0 |
| Performed steps combined with known true, false and unknown final facts | History and final-state verdicts separately | 2,484 | 0 |

The [earlier rules](differential.json) were checked again against the same revision. All 800 poker cases, 1,800 physics choices and 27 evidence combinations agreed. Across both comparisons there were 13,752 matched cases. These finite checks cover the sampled inputs. They do not prove equivalence for every possible world or compare obsolete diagnostic names.

The [task suite](task-tests.txt) passed 189 checks and skipped the optional native articulation simulator. The [related suite](related-tests.txt) passed 96, including 12 shared with the task suite. The two suites passed 273 distinct tests.

## Visual replay

Both CPU runs accepted all 4,500 unique references across 45 tasks. Every recorded field matched both archives. All 4,500 canonical plan hashes matched the previous run. The two modes agreed on every episode.

| Mode | Worker PID | Accepted | Changed records |
|---|---:|---:|---:|
| [Standalone](standalone.log) | 24060 | 4,500/4,500 | 0 |
| [Joint](joint.log) | 23464 | 4,500/4,500 | 0 |

The benchmark-compatible replay uses the default visual inputs and corrected density references, with no safety replacements or additional measurements. A pass means the supplied reference reaches EOS under the decoding policy. It does not measure learned planning or physical execution. None of the visual contexts has a physics_selection, poker_selection or research block, so the direct comparisons above provide separate coverage.

[Comparison](comparison.json) checks unique episode IDs, all recorded fields against both the [earlier replay](../replay_generalized_vla_20261226/) and the [original archive](../replay_document_bindings_20261225/), and the two modes against each other excluding only the mode label. [Plan fingerprints](inputs.json) are compared to the earlier replay, which recorded canonical operation hashes. [Differences](differences.json) records changed fields.

## Reproduction

From the repository root in PowerShell, with the original data and archived comparisons available, use a fresh directory to preserve the saved results.

```powershell
$d = 'replay_seven_vla_repeat'
New-Item -ItemType Directory -Path $d -ErrorAction Stop
Copy-Item replay_seven_vla_20261226/*.py -Destination $d
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -u -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile benchmark-compatible
}
foreach ($audit in 'inputs','inventory','semantic','differential') {
    .venv/Scripts/python.exe -m "$d.$audit"
}
.venv/Scripts/python.exe "$d/compare.py"
```
