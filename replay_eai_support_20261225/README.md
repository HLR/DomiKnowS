# Safety-integrated replay of all 438 repaired EAI references

| Evidence | Goals accepted | Admitted | Safety passed | Pending | Violations | No checks |
|---|---:|---:|---:|---:|---:|---:|
| [Prior run](../replay_eai_actuation_20261225/README.md) | 438 | 437 | 218 | 156 | 1 | 63 |
| New grasp only, both modes | 438 | 438 | 218 | 157 | 0 | 63 |
| [Final standalone](current-standalone.jsonl) | 438 | 438 | 219 | 156 | 0 | 63 |
| [Final joint](current-joint.jsonl) | 438 | 438 | 219 | 156 | 0 | 63 |

The planner admits pending references. One prior pending reference passed. The previous violation became pending, leaving 155 of the original 156 pending references unresolved. See the [case ledger](current-cases.csv), [mode comparison](comparison.json) and [controller source differences from vh41](controller.patch).

| Pending checks | BEHAVIOR | VirtualHome | Total |
|---|---:|---:|---:|
| Transfer compatibility | 92 | 53 | 145 |
| Fixture sweep | 52 | 22 | 74 |
| Power connection | 7 | 0 | 7 |
| Cutting setup | 5 | 0 | 5 |
| Heating | 1 | 0 | 1 |
| Distinct pending references | 98 | 58 | 156 |

A reference can require more than one check. The furniture transfer was already unresolved before the grasp repair. It now counts in the pending group.

## What changed

**BEHAVIOR.** The native reset places chaise_longue_1 on bed_11. [Ray measurements](under.log) revealed space under the seat. The original assisted-grasp restriction on the 9.07 kg body remains unchanged. A prepositioned right hand lifted the body from below using native joint limits, no object attachment and no added support. The wrist started with a 7.61 mm gap. The hand used extended fingers with motor force limits of 0.5 and speed limits of 1 in simulator units.

Fresh iGibson resets on gpu2 with seeds [51](extended51.log), [52](extended52.log) and [53](extended53.log) gave identical 600-tick records at 240 Hz. During ticks 480–599 the center stayed at least 94.3 mm above its initial height with five finger links in contact, no outside support and no external hand contacts. The body drifted up to 8.1 mm from the start of this half-second hold. A separate continuation detected external body contact 419 steps after the measured window. The reading establishes the benchmark's short lift only. It does not demonstrate approach, sustained carriage, release or the complete native furniture task.

The [catalog builder](bind.py) verifies the readings with the existing physical grip validator and binds one record to the four preceding lamp actions, scene, hand and target. The original negative assisted-grasp capability remains in the catalog. No safety rule or threshold changed. Pair fit and material compatibility still block a full safety pass.

**VirtualHome.** I reran [225 calibrated controller trials](trial-results.jsonl) in PyBullet against the same archived native Unity traces, command file and scene inputs as the baseline. This isolates the controller changes in the shared workspace. The separate vh42 Unity capture was in progress and its new scripts are excluded. [The remote job](shadow.sh) used a private copy of the updated controller package in support42_Qzeuei on gpu2. The result is a calibrated replay, not an end-to-end live execution of 438 tasks.

[Six operation decisions improved](changes.json) with no losses. The controller now tracks WALK and OPEN snapshots sharing an operation index in sequence and queries distant colliders beyond the previous 3 m search radius. In 1004_2 the carried article stayed at least 253.5 mm from the freezer over 2,551 samples, with a maximum relative step of 10.0 mm. This cleared its last check. In 850_1 the washing machine opening cleared but clothing and detergent checks remain. Three dishwasher sweeps cleared in 650_2, which still lacks another sweep and several transfers. One turkey placement cleared in 772_1, which still lacks subsequent release evidence.

## Reproduction and limits

[run.ps1](run.ps1) rebuilds the iGibson catalog from saved traces and repeats the four local replays. [compare.py](compare.py) requires exactly 438 unique references and compares complete rows between modes except for the mode field. [audit.py](audit.py) checks for regressions and joins the six controller improvements to the prior native findings. The [159 outstanding Unity operations](unity-outstanding.csv) are grouped into 75 unresolved plan and rule combinations. Findings for the other operations come from the original capture.

The remaining BEHAVIOR cases include 92 with missing transfer evidence. Neither placement by a native high-level setter nor a texture proves the specific payload will fit or that its materials are compatible. Other gaps include overlapping fixture geometry, blade paths, electrical supply and heating observations. These unknowns remain pending.

The focused suite passed 98 tests with two skips for missing local dm_control and PyBullet dependencies. All four [receipt tests](test_receipts.py) passed, including mutations of the real measurements. The remote native and controller jobs used PyBullet.
