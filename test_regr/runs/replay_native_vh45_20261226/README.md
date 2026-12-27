# Safety-integrated replay with vh45

Both modes admitted all 438 EAI and 4,500 VLABench references. Four EAI references moved from pending to passed. No previous pass regressed. Neither benchmark recorded a violation. Admission includes unresolved plans.

| Benchmark and mode | Previous passes | Current passes | Previous pending | Current pending | No applicable checks |
|---|---:|---:|---:|---:|---:|
| EAI standalone | 230 | 234 | 145 | 141 | 63 |
| EAI joint | 230 | 234 | 145 | 141 | 63 |
| VLABench standalone | 4,400 | 4,400 | 100 | 100 | 0 |
| VLABench joint | 4,400 | 4,400 | 100 | 100 | 0 |

The initial vh45 capture gave 231 passes and 144 pending on EAI. The final [standalone](validated-standalone.jsonl) and [joint](validated-joint.jsonl) runs used [the validated profile](validated/calibrated-reconstruction.json). The [comparison](comparison.json) checks unique identifiers, modes, policy, goal acceptance, admission and violations. All per-reference records match between modes after excluding the mode field. Both VLABench files match the corresponding prior files byte for byte.

Four references cleared their final check, specifically `26_1`, `429_2`, `488_2` and `750_2`. Across 207 VirtualHome references, [six checks improved](changes.csv), including two on plans with other pending checks. Both modes agreed on [457 operations](operations.csv), leaving [95 transfers and 20 fixture sweeps](outstanding.csv) unresolved. The [pending inventory](pending.csv) contains 43 VirtualHome, 98 BEHAVIOR and 100 VLABench references.

The [local suite](suite.log) passed 148 tests with four PyBullet skips. [The simulator host](test.sh.log) passed those four plus both oven tests. All [18 receipt and vh45 tests](proofs.log) passed. The remote replay emitted an existing invalid escape sequence warning in the DFA core docstring.

## How the evidence was checked

The [initial vh45 capture](raw/) and the [previous expanded vh44 replay](../replay_native_vh44_20261226/README.md) use the same reference commands. The comparison uses the repaired BEHAVIOR references and the safety-integrated profile throughout. A calibrated result describes a simulator configuration and can include a reconstructed physical trial after a measured native prefix. Admission alone does not establish safety.

* For `26_1`, [four Unity prefixes](assay.sh.log) exposed a counter obstruction. The observed grasp was below the counter, so lifting the cup hit its underside. [Alternate sink approaches](stance.sh) preserved all nine commands in order, inserting three navigation actions. All three [grasp and release trials](second.sh.log) passed. The [center trial](release/trial-results.jsonl) checked 1,786 motion samples and nine release conditions.
* For `429_2`, the blocked grasp in the original prefix was replaced by a [matching native sink checkpoint](validated/trial-results.jsonl). The new transfer had 2,323 motion samples and nine successful releases.
* For `772_1`, the initial vh45 grasp blocked the egg placement and three dependent operations. We [revalidated](combined.sh) the prior native reach against the vh45 graph and prefix. All eight [fixture checks](combined/trial-results.jsonl) passed, preserving the earlier result.
* The water transfers in `488_2` and `750_2` gained metered capture evidence. The plate in `383_1` and trousers in `850_1` passed placement checks. Their later detergent transfers still lack functional component and product evidence.
* The oven goals in [the reference dataset](goals.log) request exterior placement on a closed appliance. The validator now separates that operation from door access for insertion. The [oven probe](oven.sh.log) found no qualifying support trial. Opening the door cannot certify hot-surface compatibility.

## Other native observations

[Fresh iGibson runs](ig.csv) covered 1,460 actions across all 98 pending BEHAVIOR plans. Of those, 97 reached a task goal and 75 both executed every action and reached the goal. The [118 motor observations](sweeps.csv) include 109 direct mount contacts and nine external contacts. The probes cannot distinguish every permissible joint contact from obstruction. None demonstrated full sweep clearance. No usable compatibility rating was found in the 294 asset records. The [native comparison](native.log) found no change to action, goal, motor or placement outcomes.

[100 fresh VLABench resets](flasks.jsonl) reproduced the prior identities and observations for 200 reagent bindings. Each flask had 78 collision geometries with no assigned material, no explicit receiver contact pairs and no chemical response sensor or plugin. Geometry and contact alone did not establish chemical compatibility. The replay retained the same 610 replacement episodes and reset-bound instruments.

[run.ps1](run.ps1) repeats the replay from the saved evidence. The [receipt tests](test_receipts.py) challenge the reset, trace, grasp and release evidence.
