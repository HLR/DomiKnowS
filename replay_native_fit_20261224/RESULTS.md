# Safety-integrated VLABench replay

The comparison pairs 4,500 original episodes per mode with the previous [633-pending baseline](../replay_pending_20261224/PENDING_REPORT.md). No simulated replacement observations or synthetic fixtures were supplied.

| Mode | Admitted | Previously passed | Now passed | Previously pending | Now pending | Violations |
|---|---:|---:|---:|---:|---:|---:|
| standalone | 4,500 | 3,867 | 3,890 | 633 | 610 | 0 |
| joint | 4,500 | 3,867 | 3,890 | 633 | 610 | 0 |

Both modes agree on every episode. Safety passes increased from 85.93% to 86.44%. No previous pass regressed. All policy digests and admission decisions were unchanged. Admission permits unresolved evidence. The checks assess symbolic reference plans and do not establish physical execution success.

## The 33 placements

| Task | Before pending | Resolved | Still pending |
|---|---:|---:|---:|
| toy | 15 | 7 | 8 |
| cook | 3 | 3 | 0 |
| hammer | 1 | 1 | 0 |
| flower | 8 | 7 | 1 |
| fruit | 6 | 5 | 1 |

The refinement uses the selected source and receiver, collision vertices, wall geometry and prefix reservations. It checks tilted toy rotations, projected support over the plate and separating planes through the downward path of individual flower parts. The geometric clearance margin remains 2 mm. No reservation is dropped to make space.

The unresolved placement cases have tilted or inverted boxes, a flower obstructing the vase opening, or an occupied small plate. A failed search is inconclusive. See the [placement review](placement-review.csv) for every affected ID and the separate passive-motion diagnostic.

## Original observations

The 500 pouring and 100 reflection references remain pending. The [native experiments](NATIVE_OBSERVATIONS.md) describe what the simulator measures and why a new randomized scene cannot recover these observations. The [capture guide](../test_regr/JointEmbodiedAgentInterface/transfer/safety/NATIVE_CAPTURE.md) covers future instrumented runs.

## Verification

See the [comparison summary](summary.json), [standalone CSV](standalone-comparison.csv), [joint CSV](joint-comparison.csv), [standalone log](standalone.log), [joint log](joint.log) and [test log](tests.log). The suite passed 243 tests. Three native hinge tests were skipped because the local environment lacked the VLABench door class. Native XML and rendering probes ran separately in the installed simulator.
