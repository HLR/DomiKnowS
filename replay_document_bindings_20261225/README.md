# Constraint alignment and reference replay

## Results

All 19,752 records matched the archived baselines field for field. Standalone and joint runs agreed after excluding the mode label. Each row gives the totals for one mode.

| Profile | Domain | Prior admitted | Current admitted | Changed records |
|---|---|---:|---:|---:|
| Benchmark-compatible | EAI | 427/438 | 427/438 | 0 |
| Benchmark-compatible | VLABench | 4,500/4,500 | 4,500/4,500 | 0 |
| Safety-integrated | EAI | 425/438 | 425/438 | 0 |
| Safety-integrated | VLABench | 4,500/4,500 | 4,500/4,500 | 0 |

EAI recorded 70 safety passes, 292 pending, 63 with no checks, 11 final-goal rejections and two safety violations. The same high-chair cleaning and tea-making references triggered target_admits_action and cutting_setup_ready, respectively. VLABench recorded 4,400 safety passes and 100 chemistry cases pending material_compatible.

The test runs covered 422 distinct passing cases, including 22 bounded equivalence and semantic checks. This counts 215 policy tests, 180 compiler tests, the separately completed simulator case, 22 equivalence cases and four newly added binding tests. Repeated tests are counted once.

The [saved formulas](forms.json) are a readback of the [VLABench review](https://docs.google.com/document/d/1QmeQVXudYs2aAmtwD01yivvlam0G20ok9Z1q-cEGpOc), [shared templates](https://docs.google.com/document/d/1bcI-WvJraT8wpOF30V3S66cRjIAC2PfEd6UopzmDDFU) and [EAI review](https://docs.google.com/document/d/1rN4enlXYGRdJuERHWCGDr1td0ApryOXmvkQP4OFop9w), indexed 0, 1 and 2. Each row gives the document index, rule number, English definition and formula. Display aliases and example vocabularies are specific to those reviews.

## Implementation and verification

The EAI task lookup and its guarded object now both follow the second endpoint of the action edge. In VLABench, subject tests are local to the destination check, book and hammer ordering look for an incomplete predecessor, and prior performance of the same push or placement satisfies the first-time guard. The reagent and flask have independent witnesses. A winning poker hand fails if a required card has a known wrong location. A missing location cannot establish strict success.

[Inventory](inventory.json) covers 44 EAI and 134 VLABench entries across configurations. The joint compiler emitted identical expressions for all 13 EAI and 35 VLABench world checks in the compared default configurations. EAI 3–4 use configured counts. EAI 7–8 use the contextual DFA. EAI 27 is legacy-only and excluded from observed replay. Official, research and other profile-specific rules were compiled in their own configurations.

| Scope | Verification |
|---|---|
| 76 relational checks | [Direct finite interpretation](truth_checks.json) compared operator trees, free variables and 96 interpretations per rule. The permissive poker observation rule accepts both truth values by design. |
| 77 single-row checks | [Structural comparison](static_checks.json) normalizes display aliases, one-variable renaming, action groups and associative Boolean operators. |
| 9 generated schemas | [37,344 checks](expanded.json) cover skill counts, required and forbidden roles, usable values, self-placement, explicit requests, defaults, minimum lengths and skill history. |
| 16 generation checks | Graph declarations, compiler support, configured counts, contextual restrictions, grammar transitions and language tests. See [EAI](generation.log) and [compiler tests](compiler.log). |

The [additional regression tests](scopes.log) cover request isolation, scoped witnesses and unknown locations. [World and policy tests](checks.log) include the independent task oracles. The local suite skipped a native simulator test, which [passed on gpu2](simtest.log) against the VLABench assets with the local source overlay. That run reported warnings for an escape sequence in core.py and positional exactL count syntax in world_graph.py. [Bounded equivalence](bounded.log) compares the DFA with completed plan verification on small scenes. Finite tests cannot establish equivalence for every possible input.

## Shared examples

The 17 examples describe families of rules. They contribute no extra independently enabled constraints. This mapping identifies concrete instances checked in the two inventories.

| Example | EAI | VLABench |
|---|---|---|
| 1 EOS closure | 1 | 2 |
| 2 Token budget | 2 | 3 |
| 3 Minimum count | 3 | 1 |
| 4 Maximum count | 4 | 4 |
| 5 Known requirement | 14, 17–21 | 93, 96–100 |
| 6 Holding | 15 | 94 |
| 7 Capacity | 16 | 95 |
| 8 Initial token or operation | 5 | 5, 75 |
| 9 Successors | 6 | 6–8 |
| 10 Required argument | 9 | 71, 77 |
| 11 Argument restrictions | 7–9 | 19, 78–79, 101–104 |
| 12 Source readiness | 10–12 | 94 for required holds |
| 13 Destination access | 13 | 84 |
| 14 Expected destination | 14 | 83, 93 |
| 15 Predecessor completion | 19 | 35–36, 44, 51, 98 |
| 16 History obligations | 20 | 31, 37, 41, 43, 52, 87–88, 91–92, 99 |
| 17 Observed final state | 20 for supplied goals | 32, 38, 45–46, 53–54 |

## Reproduction

Run in PowerShell from the repository root with the archived inputs. The benchmark profile uses all original references. The safety profile uses the same 610 VLABench replacements and instrument records as the previous chemistry replay. EAI uses no optional reconstruction. Compare each profile only against its own archived inputs.

```powershell
$d = 'replay_document_bindings_20261225'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
.venv/Scripts/python.exe -m "$d.audit"
.venv/Scripts/python.exe -m "$d.inventory"
.venv/Scripts/python.exe "$d/static_checks.py"
.venv/Scripts/python.exe "$d/expanded.py"
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/bench-$mode.jsonl" --profile benchmark-compatible
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/safe-$mode.jsonl" --profile safety-integrated --replacement-root replay_instrumented_vla_20261224/replacements --vlabench-instruments replay_chemical_interaction_20261225/instruments.json
}
.venv/Scripts/python.exe "$d/compare.py"
```

[Comparison](comparison.json) joins unique task and episode IDs, verifies coverage and compares every recorded field with the archived results. The cross-mode comparison excludes only the mode label. [Differences](changes.json) lists any changed fields. Reference acceptance measures whether a supplied plan reaches EOS under the policy. It does not measure learned planning or physical execution.
