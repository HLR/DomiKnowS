# VirtualHome calibrated reconstruction on gpu2, vh46cal

Both EAI DFAs accepted the same 427 of 438 reference plans. Both selected the same 425 after safety evaluation, including all 207 VirtualHome references. The accepted and selected identities matched vh45 for both validation profiles. Physical evidence below is scoped to the calibrated reconstruction.

| Measure | vh45 | vh46cal |
| --- | ---: | ---: |
| Completed full Unity scripts | 108 | 107 |
| Unsuccessful full Unity scripts | 99 | 100 |
| VirtualHome plans with outstanding evidence | 45 | 43 |
| Transfer compatibility | 40 | 38 |
| Fixture sweep clearance | 13 | 13 |
| Power connection | 0 | 0 |
| Pending VirtualHome plan and rule pairs | 53 | 51 |
| Pending pairs across all selected EAI references | 193 | 191 |
| Verified operations of 457 | 337 | 341 |
| Unknown operations | 120 | 116 |

The original-benchmark profile retains 305 outstanding VirtualHome pairs and 445 across selected EAI references. A plan with several unknown transfers contributes one transfer pair. A successful placement can therefore leave a plan pending. Unity script completion is independent of DFA acceptance.

## Recorded outcomes

- `397_1` and `594_2` cleared their dish soap transfers to plates. For the held plate the query temporarily exposed its authored collider at the measured pose. The observation bound the impact surface, parcel delivery and return to the same objects. The stationary plate used an added approach. These are simulated deliveries and establish no chemical suitability outside the reconstruction.
- `327_2` operation 6 passed after a recorded turn with the plate in hand. `826_1` operation 9 passed with an outward approach carrying a fork. The trials sampled 1,585 and 1,735 poses respectively and each passed nine settling tests. The former still lacks a verified dishwasher dispenser and detergent. Later placements in the latter still need a clear route and verified release history.
- `429_2` operation 8 failed the initial basin approach with up to 27 mm counter overlap. A separate fresh recording in `basin5` passed 2,315 samples, 27 mass trials and nine settling tests. Replay requires the same reset, grasp, object, prefix and prior loads. The initial result is retained in the controller archive. This is a feasible approach, not a guarantee across all controller runs.
- `341_1` alone changed full-script status. Unity reported unavailable post-action visibility. Its cupboard sweep remained verified and the plate placement remained unknown. The extended timeout recovered `826_1` and its checkpoint retries. All 207 scripts returned simulator outcomes.

## Evidence requirements and limits

1. Alternate approach and turn recordings bind the carried article, actual hand path and ordered release to the placement trial. Shortened opening stances stay diagnostic because they change the preceding sweep.
2. Native slot matching separates disjoint approach and release windows. Selection retries can add navigation while preserving all original operations and object IDs. For `26_1` the recovered grasp still conflicts with the kitchen counter.
3. Dosing requires component identity, material suitability, capacity, continuous mass accounting and spill checks. The installed Unity appliances lack calibrated mass telemetry. The reader can validate recordings but cannot supply absent measurements.
4. Coffee checks distinguish the appliance and its attached lid or filter from a separate pot. Missing parts and unverified grades remain unknown.
5. Plate delivery requires an actual target surface and an observed stream bound to the receiver. A mesh query alone cannot satisfy delivery.
6. Sweep checks bind moving parts to the corresponding housing and action. The toilet in `323_2` had 18 frames with lid and housing mesh intersections. Missing mail, drawer and switch bindings remain unresolved.

## Verification


The 116 unknown operation records comprise 96 transfers and 20 sweeps. Of the transfers, 32 depend on unverified earlier releases and 24 lack functional components. No previously verified operation was lost. Of the 107 completed scripts, 20 retain outstanding evidence. Of the 100 unsuccessful scripts, 77 have no outstanding checks among the assessed operations.

| Regression suite | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| gpu2 physics | 133 | 0 | 0 |
| gpu2 DFA | 150 | 10 | 0 |
| Windows safety | 758 | 36 | 0 |
| Windows EAI and joint | 1,728 | 39 | 2 |

The two failures in `test_source_stage2.py` concern observed EAI goal overrides and wrong-instance or destination progress. Both reproduce on the earlier baseline. The broader suite also emitted a tensor conversion warning.

The gpu2 stage is `~/experiments/eai_igibson_replay/vh46cal`. The primary replay and supplemental controllers used different instrumented builds as the changes were developed. The evidence package includes controller hashes, staged sources, first-pass results and the additional basin recordings. Run `verify46.py` beside the evidence ZIP to compare identities, decisions, pending pairs and changed trace hashes. The calibrated profile digest is `fb3e558b1afd5ffc2b2c7cae72df592312678de55e28da2503b790679e3ebf0b`.
