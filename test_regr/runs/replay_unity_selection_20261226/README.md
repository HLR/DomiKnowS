# Unity object selection and safety replay

Each row compares the same 438 repaired EAI references before and after the Unity retry. All runs accepted 438 references. Admission allows pending cases. The safety checks were inapplicable to 63 references in every run.

| Evidence and mode | Admitted | Passed | Pending | Violations |
| --- | ---: | ---: | ---: | ---: |
| Original standalone | 437 → 437 | 214 → 215 | 160 → 159 | 1 → 1 |
| Original joint | 437 → 437 | 214 → 215 | 160 → 159 | 1 → 1 |
| vh44 standalone | 438 → 438 | 229 → 229 | 146 → 146 | 0 → 0 |
| vh44 joint | 438 → 438 | 229 → 229 | 146 → 146 | 0 → 0 |

In the [original comparison](comparison.json), `688_1` gained two sweep checks and both glass-to-sink transfer checks, moving from pending to passed. `286_2` cleared the fixture sweep but still needs material and fit evidence. Fourteen of the 15 newly completed scripts remain safety-pending. The one earlier iGibson furniture violation persisted. The [trial ledger](trial-results.jsonl) grew from 229 to 244 trials with no lost passes.

The [separate vh44 comparison](vh44/comparison.json) uses newer fixture and iGibson evidence. No EAI decision changed. The [trial ledger](vh44/trial-results.jsonl) grew from 247 to 249. Two new coffee-maker transfers in `721_2` did not pass. **One lower-level trial regressed** at operation 8 of `826_1`. The [control](vh44/control/trial-results.jsonl) used a dedicated reach trace for the fork-to-dishwasher transfer with 2,493 samples. The full reconstruction encountered an obstructed grasp before sampling. The reference stayed pending for material compatibility and fit. The earlier pass was not substituted for the new observation.

## Native execution

The [previous action replay](../replay_unity_actions_20261225/README.md) left 33 of its original 65 scripts unsuccessful. We retried those 33 in instrumented VirtualHome. The other 174 Unity results were reused unchanged. **15 of the 33 completed**, raising completions from 32 to 47 of 65 and from 106 to 121 of all 207. That leaves 18 in this group and 86 across Unity. The separate `vh44` control already completed `446_2`, `783_1` and `826_1` and had 107 completions overall. With its other 174 records frozen it reached 119, a gain of 12.

Of the **16 object selection failures**, eight completed. Three involved water, four involved sinks and one involved cereal. Another, `26_1`, got past selection but could not plan the cup placement. The [per-script ledger](actions.csv) records the deepest planner attempt separately from live execution. A speculative planner step or a successful prefix does not count as a completion.

The opt-in `VH_SELECTION=1` controller searches for complete NavMesh paths when authored interaction positions are missing. It checks visibility against the selected instance or clear access above a thin sink plane. Route helpers retain the original commands, release and reacquire specific held items, and free the matching hand after a successful put-back in the planner successor. The live tool controller can try alternate metering routes and check contact on a held surface. The [observations](observations.json) and [comparison code](compare.py) check command order, final resume position, tool IDs and measured endpoints. These are calibrated reconstructions using instrumented Unity and sometimes proxy objects. They do not establish stock-asset or real-world safety.

| Remaining stop | Evidence |
| --- | --- |
| Object selection (7) | `415_1` held glasses, `481_2` paper without an opening mechanism, `509_2` napkin without a waypoint, `553_2` soap placement on a held plate, `617_2` nightstand access, `670_2` desk without a switch, `875_1` pillow without a usable collider. |
| Planner (6) | `26_1` and `171_2` cup to sink, `310_2` cereal to coffee maker, `755_2` cereal to pan, `896_2` notes to held novel, `699_1` seated turn to computer. |
| Live tool (5) | `181_2` blocked pour route, `31_1` sink beyond reach, `341_1` reading dwell unconfirmed, `397_1` scrub contact lost, `988_1` wash spray missed. |

## Reproduction

From the repository root, run `./replay_unity_selection_20261226/run.ps1` and then repeat with `-Extended`. Each runs the full safety-integrated EAI replay with repaired references in standalone and joint modes, then checks the 438 task IDs and 207 Unity profile bindings. The original comparison uses the controller capabilities and the extended comparison uses the support capabilities. Both use the same scripts13 command set.

The [stage map](stages.json) records the last conclusive full attempt per script across D, F, G and H. [Build logs](build.log) identify the different builds. D supplied diagnostic prefixes. The archived results are from incremental retries. A fresh run uses the current controller for all 33.

On the configured private simulator host, the workflow requires the existing pinned stages, Docker image, Unity installation and calibration data. Launch from Windows with `.venv/Scripts/python.exe replay_unity_selection_20261226/launch.py vhSelectFresh` using an unused name. Run [assemble.sh](assemble.sh) on gpu2 with arguments `vhActionsJ vhSelectFreshMain vhSelectFresh` and separately `vh44 vhSelectFreshLatest vhSelectFresh`. Use [collect.py](collect.py) with `vhSelectFreshMain` for the main artifacts. Copy results.jsonl, trial-results.jsonl and calibrated-reconstruction.json from the second output into the local vh44 directory. Keep vh44/control unchanged. Then run both PowerShell replays.

[Local tests](tests.log) skip the PyBullet cases. The [Linux run](remote-tests.log) includes them. Both the Unity build check and simulator assays ran on CPU.

