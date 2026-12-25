# VirtualHome calibrated reconstruction on gpu2

The standalone and joint EAI DFAs made the same selections as in vh34. Both selected 425 of 438 references under the safety-integrated policy, including all 207 VirtualHome references. Benchmark acceptance was 427 of 438. The calibrated profile left 250 checks pending across selected EAI plans, including 140 outside VirtualHome. The original-benchmark profile retained 445 pending checks including 305 in VirtualHome.

## What changed in VirtualHome

| Rule | Previously pending plan/rule pairs | Now pending | Operations resolved | Operations still pending |
| --- | ---: | ---: | ---: | ---: |
| Transfer compatibility | 77 | 64 | 14 | 153 |
| Fixture sweep clearance | 49 | 43 | 9 | 70 |
| Power connection | 12 | 3 | 9 | 3 |
| Total | 138 | 110 | 32 | 226 |

Counting a rule once per plan leaves 73 plans with pending checks, down from 96. All 32 changes among 457 unique operations across the three rules and pour setup were unknown to passed, exactly matching the qualifying trials. Both operation audits agreed. Repeated operations explain why 32 measurements removed 28 plan/rule pairs.

Unity expanded all 207 reconstructed scenes. The same 87 complete scripts succeeded as in vh34. The other 120 scripts were unsuccessful. Of the 134 plans with no pending calibrated checks, only 64 completed in Unity. A passing fixture trial can use a bounded prefix. It makes no claim that later commands succeeded.

## Six changes and evidence limits

1. **Power.** The simulated lamp uses a sealed 5 V supply. The adapter checks the selected proxy, dry reset, circuit response and synchronized switch transitions. In 11_1 a compensating SWITCHOFF reverses the unintended TOUCH pulse before SWITCHON. Nine switches qualified. Plans 197_2, 585_1 and 715_2 still lack a verified actuation. The outlet substitute and failed prefixes cannot establish a connection.
2. **Pour.** Seven acquired sources passed metering and gravity probes at five offsets in assigned liners. These inserts and the probe dimensions are scenario assumptions. The probes do not simulate fluid chemistry or verify stock container materials.
3. **Placement.** Four occupied-scene clones passed a vertical approach and all nine load/friction release trials. These are candidate poses for dry padded supports with rigid payload proxies. A Unity arm reaching those poses was not established.
4. **Moving objects.** Measured door tracks include step bounds, avatar coverage and carried meshes reconstructed at recorded poses. Both directions passed for dishwashers 190_1 and 487_1. The cupboard opening in 341_1 and dishwasher opening in 856_1 passed. The latter closing stayed pending.
5. **Cabinet mounting.** Raising the complete mounted assembly 14 mm cleared the floor screen. Only 317_2, 788_1 and 850_2 also passed the avatar and endpoint checks. The recorded avatar tests still block 532_1, 755_2 and 710_2.
6. **Wearables.** Three successful grasps passed the free-site and attachment tests using a modeled clip and measured avatar span. These trials do not certify garment deformation or original headset geometry.

The remaining transfer operations comprise 121 PUTBACK, 16 PUTIN, 13 POUR and three PUTON. The outstanding fixture motions comprise 43 OPEN and 27 CLOSE. Missing or conflicting observations stay unknown. Unresolved checks alone do not prove a collision.

## Reproduction and audit

Use the activated gpu2 stage at `~/experiments/eai_igibson_replay/vh35`. Keep the Unity traces, historical scene, input manifests, scripts13.json and calibration/standalone.jsonl together. The calibration input records pre-operation identities from the earlier explicit replay. Only the event, object and state bindings are used. The runtime verifies prefix, state, operation, rule and reset before admitting measurements. The original profile ignores modeled fixtures.

The stage contains 207 full runs, nine bounded, 87 isolated, 29 appliance, 80 extra and 26 grasp prefixes. Use the --v10 worker for these measurements. The extra and grip directories point to separate isolated worker stages. Use a copy of the stage to regenerate outputs.

```bash
bash rebuild_profiles.sh --v10
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint; do
    bash replay.sh "$mode"
    bash run-audit.sh "$mode"
done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit
```

A second build from the base calibrated envelope reproduced profile SHA-256 `47435d73f4f76fbf5f8462e43de313f0a3029c19cd6c4371dfb9b0e0ba7dab5e`. Only the calibrated reconstruction includes these synthetic trials. Keep the profile within the planning simulator.

Local regression results were 693 passed and four skipped for unavailable VLABench dependencies. All 27 focused tests passed inside the gpu2 replay container. The instrumented build passed 64 controller contract checks.
