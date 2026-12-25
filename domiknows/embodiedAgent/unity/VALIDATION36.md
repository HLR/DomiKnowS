# Calibrated VirtualHome validation on gpu2

## Results

The standalone and joint EAI DFAs agreed on the selected references and pending rules in both profiles. Both accepted 427 of 438 benchmark references and selected 425 under safety-integrated planning. The two additional exclusions were BEHAVIOR references. The accepted IDs were unchanged from vh35. Both selected all 207 VirtualHome references.

| Selected plan and rule pairs pending | vh35 | vh36 |
| --- | ---: | ---: |
| Transfer compatibility | 64 | 64 |
| Fixture sweep clearance | 43 | 40 |
| Power connection | 3 | 0 |
| VirtualHome total | 110 | 104 |
| Other EAI | 140 | 140 |
| EAI total | 250 | 244 |

There were 69 VirtualHome plans with outstanding checks, down from 73. Both operation audits agreed across 457 distinct operations for four rules. Of the 226 previously unknown operations, six passed. One previously passing operation lost clearance, leaving 221 unknown (153 transfer, 68 sweep). No additional plan and rule pair became pending.

The original-benchmark profile retains 305 outstanding VirtualHome pairs and 445 across selected EAI references. Model assumptions in the calibrated profile are restricted to simulation. They do not establish original equipment specifications.

## Physical replay

All 207 full scripts were attempted. The frozen batch includes targeted reruns for corrected fixtures and power controls. 93 completed in Unity, up from 87, and 114 were unsuccessful. Of the 93, 68 had no pending calibrated safety checks. The other 25 still need evidence. Of the unsuccessful scripts, 70 had no pending checks. Absence of pending checks does not guarantee execution.

A subsequent controller retry completed 419_2 with a measured 40 mm chair pull. It is recorded separately in recovery2. It was excluded from the frozen batch and the two DFA replays. The simulator still could not establish sight to the washer in 27_2.

## Implementation and remaining limits

1. **Mounts and sweep resolution.** The worker shifts the pinned freezer assembly and its contents by −120 mm on Z and the toilet by +50 mm on Z. A native closing stroke reconciles the initial upright toilet lid with the graph before opening. Freezer 528_1 passed with 19,528 part samples, 1.80 mm minimum gap and a 0.7 mm interpolation travel limit. This assumes shortest-arc rotation and linear translation. The toilet cleared the shower but overlapped its own housing collider by up to 73.5 mm. It remains pending.
2. **Washer access.** An articulated dishwasher access shell supplies a working open interaction while retaining the washer identity in the logical plan. Bathroom loads use the original class and a prefab override. Kitchen loads use an explicit substitution and remove the inconsistent washer-on-basket support. Plans 417_1, 850_1 and 954_2 now complete. Table and avatar contacts or insufficient clearance still block certification. This proxy does not model a complete washing cycle.
3. **Dishwasher, rack and avatar.** Native approach points favor lateral access. Each measured transfer checks the occupied scene, existing loads, the held trajectory including disabled collider phases, intended tray or support, and release stability when clearance permits. Opening 856_1 at index 3 regressed to unknown with 35 and 29 contact samples in the main and appliance runs. Closing was already pending. The cabinet openings at index 3 in 710_2 and 755_2 passed on the new traces. These changes are sensitive to avatar pose.
4. **Action recovery.** The calibrated worker uses room waypoints, first-hit visibility and explicit actuator endpoints. Chair pull, plug and facing actions fail closed if the controller does not produce a matching receipt. Parser and visibility recovery remain partial. For example, 721_2 reached an unsupported POUR and 392_2 failed visibility after a pull. Native garment removal, washing and dispensing are not generally available.
5. **Insertion.** The payload checker uses active occupancy, a receiver-specific liner, access, collision checks along the recorded path and nine load/friction combinations for eligible releases. No additional transfer qualified. Thirteen freezer placements encountered freezer geometry, one encountered a drawing and two lacked an eligible single-payload trial. Vertical settling is constrained by support contact and bounds. Drift measures lateral motion. New placement paths and persistent loading controllers remain necessary where measured paths fail.
6. **Power.** 585_1 uses separate simulated switches with unique actuation windows. 715_2 routes through the actual light room and records insertion into a simulated socket. 197_2 uses the measured chair pull and a pilot lamp representing a switched outlet. The model tests an isolated 5 V circuit. These outcomes apply only to the calibrated model.

## Verification and reproduction

The main local regression run had 719 passes and four VLABench dependency skips. Following the final controller and drift edits, focused local and gpu2 replay-container runs each had 46 passes and one skip for PyBullet. The skipped release experiment was run directly in the gpu2 physics environment and passed with about 0.012 mm lateral drift. The Unity build ran 64 controller contract checks. The replay container emitted an existing Python escape-sequence warning in the DFA core.

The stage is `~/experiments/eai_igibson_replay/vh36`. Use the activated environment and a copy of the stage to regenerate evidence. The archived runs include the original stage build and targeted fixture-specific rebuilds. The deployed observer includes the later recovery changes. Rebuilding the profile from the recorded data with the final Python modules reproduced the calibrated SHA-256 `47e93d63d44a9728c7128ad2615cbd4225b8bd43708ff8e5494f483c6e36757a`.

```bash
bash rebuild_profiles.sh --v11
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
```

The evidence archive includes both profiles, replay decisions, per-operation results, controller tests, trial measurements and additional retry records. The large raw Unity traces remain on gpu2.
