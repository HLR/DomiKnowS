# VLABench native evidence replay

All 4,500 references ran in each safety-integrated mode. The comparison uses the [633-pending baseline](../replay_pending_20261224/PENDING_REPORT.md). The working tree includes concurrent updates to the insertion and support checks. Each of three full result files per mode was byte-identical to the others for that mode. The modes agree on every field except the mode identifier.

| Mode | Safety passed | Pending | Admitted | Violations |
|---|---:|---:|---:|---:|
| Standalone | 3,867 → 3,890 | 633 → 610 | 4,500 → 4,500 | 0 → 0 |
| Joint | 3,867 → 3,890 | 633 → 610 | 4,500 → 4,500 | 0 → 0 |

All previous passes were preserved. No admission or policy digest changed. These results measure symbolic checks of reference plans. Physical dispatch still requires live evidence.

Of 33 placements previously lacking a witness, the native collision geometry cleared 7 toy, 7 flower, 5 fruit, 3 cooking and 1 hammer references. The search did not establish clearance for 8 toys, 1 flower and 1 fruit.

The [native inventory](model-inventory.json) matched all 600 remaining non-placement episodes by original scene hash. All 17 source and 12 destination XML models used by 700 pours had zero sensors. The 500 pour episodes require original dose, fill, capacity and stream measurements. The 100 chemistry episodes also need material compatibility. No archived mirror component contained the original explicit button mapping and ratios. [Native observations](../replay_native_fit_20261224/NATIVE_OBSERVATIONS.md) describe the inversion, mirror and passive pose experiments. No substitute measurements were used for the benchmark.

The [capture guide](../test_regr/JointEmbodiedAgentInterface/transfer/safety/NATIVE_CAPTURE.md) documents the sensor interfaces. The [live reader log](live.log) tests two newly generated native panels, separate from the benchmark.

Run `python replay_native_20261224/compare_native.py` from the repository root to reproduce the [comparison](comparison.json), [standalone CSV](standalone-audit.csv) and [joint CSV](joint-audit.csv). The [combined regression run](combined-tests.log) passed 192 tests with 3 native hinge tests skipped locally.

