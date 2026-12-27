# Safety-integrated EAI replay with vh42 and native BEHAVIOR probes

| Run | Goals accepted | Admitted | Passed | Pending | Violations | No checks |
|---|---:|---:|---:|---:|---:|---:|
| [Previous](../replay_eai_support_20261225/README.md) | 438 | 438 | 219 | 156 | 0 | 63 |
| [Standalone](current-standalone.jsonl) | 438 | 438 | 221 | 154 | 0 | 63 |
| [Joint](current-joint.jsonl) | 438 | 438 | 221 | 154 | 0 | 63 |

All 438 repaired references matched between modes after excluding the mode field. No policy or admission changes, new missing fields or reopened passes occurred. Admitted references include pending cases. See the [case ledger](current-cases.csv) and [comparison](comparison.json).

## New evidence

I used the fresh vh42 Unity capture generated concurrently on gpu2. The command file is byte-identical to the previous native run. The [four script gains](script-changes.json) increased native completions from 98 to 102 among 207 scripts. These are separate from safety decisions. Recomputing the previous traces in an isolated [controller run](shadow.sh) reproduced the prior calibrated archive byte for byte. The full replay used the new calibrated archive and the same iGibson capability catalog as the previous replay. It evaluates modeled safety, not end-to-end physical execution.

[Seven controller checks](operation-changes.json) gained evidence across six references. A plate returned to a table cleared 710_2. Two glass returns to a sink cleared 788_1. Dishwasher closures improved 327_2 and 650_2, a glass return improved 532_1 and a pour improved 755_2. Those four references still require other evidence. The extra trial in 532_1 captured a cabinet close that did not reach its endpoint. All 225 previous trial keys matched the same prefixes, state hashes and commands in the 226 new trials.

On gpu2 I ran [single-joint alternatives](alternatives.jsonl) for all 12 operations in the six BEHAVIOR references missing only fixture clearance. Of 33 candidates, 26 could satisfy the native state predicate in isolation. All 33 had contact at the initial tick. The shallowest overlap was 4.65 mm. None supplies a clear controller trajectory.

I also reset all 92 BEHAVIOR scenes missing transfer evidence and inspected [1,030 native instances](inventory.jsonl). No independent compatibility, rated load or power supply metadata appeared. The [522 prior placement diagnostics joined to asset groups](transfer-assets.csv) include 313 with multiple material alternatives, 206 with single labels and three without both labels. The simulator uses those groups for randomized visual materials and friction. They do not certify pair compatibility or collision-free fit. No new BEHAVIOR observation was promoted to a safety fact.

## Remaining checks

| Rule | BEHAVIOR | VirtualHome | Total |
|---|---:|---:|---:|
| Transfer compatibility | 92 | 50 | 142 |
| Fixture sweep | 52 | 20 | 72 |
| Power connection | 7 | 0 | 7 |
| Cutting setup | 5 | 0 | 5 |
| Heating | 1 | 0 | 1 |
| Distinct pending references | 98 | 56 | 154 |

Checks overlap. The [native Unity ledger](remaining.csv) covers 152 outstanding operations, including 36 missing grasp traces, 32 without a qualifying trajectory and 20 unverified earlier releases.

[Run the replay](run.ps1) with the repository virtual environment to repeat both modes and the audits using saved observations. The focused suites passed 103 tests with four dependency skips for dm_control and PyBullet. [Eight additional tests](test_measurements.py) passed, including counterexamples to all seven new positive readings. The native probes ran with PyBullet on gpu2.
