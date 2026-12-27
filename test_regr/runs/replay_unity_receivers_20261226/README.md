# Unity receiver and object selection replay

The ten failed scripts from the [interaction replay](../replay_unity_interactions_20261226/README.md) were rerun in the instrumented Unity player. Four completed, including one of five prior selection failures. The remaining six had four selection stops and two placement stops. The [action ledger](actions.csv) records the deepest speculative planner step separately from the last executed callback. A completed prefix earns no completion credit.

| Matched evidence | Unity scripts completed before | After | Unchanged records |
| --- | ---: | ---: | ---: |
| Original | 129/207 | 133/207 | 197 |
| vh44 | 127/207 | 131/207 | 197 |

Only the ten failures were resubmitted to Unity. Both safety replays cover all 438 repaired EAI references. The independent vh46 and later campaigns have different evidence sets and are excluded from this comparison.

## Safety-integrated EAI results

Every run accepted 438/438 benchmark references. Each profile matched its baseline in both modes. Standalone and joint agreed on every reference after removing the mode field. Only reconstruction fingerprints changed relative to the prior replay.

| Profile and modes | Admitted | Passed | Pending | Violation | No checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Original](comparison.json), standalone and joint | 437 | 217 | 157 | 1 | 63 |
| [vh44](vh44/comparison.json), standalone and joint | 438 | 231 | 144 | 0 | 63 |

The existing original-profile violation concerns a BEHAVIOR chaise longue grasp. All four newly completed scripts remain pending. The two mail scripts lack independent fixture sweep clearance. The dish and bookmark scripts lack material and pair-fit evidence. Each trial ledger grew from 250 to 252 with no lost passing trial. The two new dish-rack transfer trials at operations 16 and 21 of `31_1` failed the calibrated actuator verification requirement.

## What Unity executed

These are calibrated diagnostic runs with `VH_SELECTION=1`, `VH_INTERACTIONS=1` and `VH_RECEIVERS=1`. The [observations](observations.json) include the original action plans, native commands, object IDs and live actuator receipts. The [comparison](compare.py) checks that the original plan remains identical, the native sequence remains ordered, tool identities match and the final native callback resumed.

| Script | Failure and measured result |
| --- | --- |
| `31_1` | The counter obstructed the low sink approach. The route puts down the bowl and reacquires it. The hose cleared the counter at 0.26 m above the port. Five units arrived with zero spill and both scrub and rinse sequences completed. |
| `481_2` | The mail proxy was an unopenable paper object. An instrumented flap on the same ID opened and closed in 55 ticks each. A local keyboard sensor acknowledged one 5 mm keypress and the button proxy completed PUSH. |
| `699_1` | A standing turn replaced the infeasible seated turn by inserting STANDUP before TURNTO. The agent moved the mail to the desk, opened it, read the held check and typed. |
| `896_2` | The upright novel could not support the oversized notes proxy. The reset fixture lays the book flat on the same desk and scales the bookmark proxy in its plane to about 108 × 90 mm. After the agent stood, approached, grasped and read the book, the adapter restored its flat orientation at the original return pivot. The native placement used a centered candidate. All four corners retained support for three physics samples after release. |

The flap and key are fitted simulator components. The keyboard must be plugged in and near one explicitly switched computer. The receiver acknowledges local input only. These observations cannot establish stock asset behavior, OS input, material compatibility or safe fixture clearance. The book return corrects orientation directly and does not measure a swept rotation. The bookmark dimensions are a fixture assumption.

## Remaining six

| Script | Blocker and needed evidence |
| --- | --- |
| `509_2` | Clothing maps to loose napkins on the bed. The first is unselectable and has no worn attachment to remove. A wearable model with verified dressing, lying and sleeping endpoints is needed. |
| `617_2` | The nightstand has a single solid collider with no independently movable drawer. The plan requires OPEN before retrieving the novel. |
| `670_2` | The desk has static collision geometry and no openable drawer. OPEN is required before keyboard placement. |
| `875_1` | The pillow renderer is displaced from the graph pose and has no physical collider. Grasp, bed placement, lying and sleep remain unverified. |
| `310_2`, `755_2` | Ground coffee and pasta are represented by cereal boxes. Relocating the water or pan to the counter still yielded no feasible PUTBACK of the box onto the coffee maker or pan. Ingredient and receiver geometry are needed to verify a transfer. |

## Reproduction and limitations

Run `./replay_unity_receivers_20261226/run.ps1` from the repository root and repeat with `-Extended`. Both runs use scripts13. The original uses controller capabilities and the extended run uses support capabilities. The comparison checks the profile fingerprint for each Unity row and compares every task after excluding the mode field. Admission may include pending references.

A new simulator run needs the configured gpu2 installation and its pinned Docker image. Run `.venv/Scripts/python.exe replay_unity_receivers_20261226/launch.py vhReceiverFresh` with an unused stage name. On gpu2 run [assemble.sh](assemble.sh) separately with `vhInteractMain vhReceiverFreshMain vhReceiverFresh` and `vhInteractLatest vhReceiverFreshLatest vhReceiverFresh`. From Windows run [collect.py](collect.py) with `vhReceiverFreshMain`. Copy results.jsonl, trial-results.jsonl and calibrated-reconstruction.json from the second assembly into vh44 before replaying.

[Stage provenance](stages.json) uses the last conclusive attempt, including failures. Stage A ran all ten and diagnostic prefixes. B retried the sink and book. C–F tested mail and book variants, and G–K tested bookmark placement. The aggregate combines incremental builds and may vary on rerun. An earlier mail attempt in E stopped at 1.313 m against a 1.30 m limit. F completed both mail scripts. The [final build](final-build.log) includes per-request fixture cache isolation added after the runs. The [host suite](remote-tests.log) passed 105 tests including the seven PyBullet checks skipped by the [local suite](tests.log).
