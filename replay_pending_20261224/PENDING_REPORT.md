# VLABench safety-integrated replay

The full reference replay checked 4,500 episode IDs in each mode. The comparison pairs each result with the same mode and ID in the [previous fit run](../replay_fit_20261224/RESULTS.md). The reference replay used the original observations, with no supplied instrument file.

| Mode | Admitted | Previously passed | Now passed | Previously pending | Now pending | Violations |
|---|---:|---:|---:|---:|---:|---:|
| Standalone | 4,500 | 3,652 | 3,867 | 848 | 633 | 0 |
| Joint | 4,500 | 3,652 | 3,867 | 848 | 633 | 0 |

Safety passes increased from 81.16% to 85.93%. All 3,652 previous passes were preserved. No admission, policy digest or rule rejection changed. All standalone and joint results match by episode after removing the mode field. Admission permits unknown evidence in this profile. These are symbolic safety checks and do not measure physical execution success.

## Previously pending references

| Task | Previously pending | Newly passed | Still pending |
|---|---:|---:|---:|
| add_condiment | 400 | 0 | 400 |
| cook_dishes | 50 | 47 | 3 |
| hammer_nail_and_hang_picture | 5 | 4 | 1 |
| insert_bloom_flower | 20 | 14 | 6 |
| insert_flower | 55 | 53 | 2 |
| reflection_qa | 100 | 0 | 100 |
| select_fruit | 11 | 5 | 6 |
| select_toy | 107 | 92 | 15 |
| take_chemistry_experiment | 100 | 0 | 100 |
| **Total** | **848** | **215** | **633** |

### Placement

The geometric search resolved 215 of 248 previous fit gaps. It tests rotated toy bounds, the actual center of the vase opening, individual flower parts, gravity on tilted supports, additional slot locations and a side orientation for tools. The remaining 33 plans include 15 toy placements, 8 flower insertions, 6 fruit placements, 3 cooking plans and 1 hammer return. A failed geometry search cannot establish that a transfer is impossible.

### Missing independent evidence

The [input audit](inputs.log) found an instruction and two images per pour or reflection reference. The saved component metadata omits liquid dose, pre-pour fill, calibrated capacity, stream clearance and mirror reflectance. The benchmark pour condition checks inversion. Its separate metered example assumes a charge and initial fill. Neither establishes the actual liquid state for these references.

* 400 condiment references and 100 chemistry references still require liquid measurements. The 100 chemistry references also need material compatibility. There are 700 individual pours because each chemistry plan pours three times.
* The isolated MuJoCo probe verified all 300 button actuators on the 100 reflection panels. The saved scenes lack the original randomized button-to-reflectance mapping. No answer was derived from the reference button, task condition or a fresh random reset.

The [measurement inventory](measurement-gaps.csv) lists the reset and prefix keys needed for original telemetry. It is an index for data collection, never a source of verdicts. The [planning measurement interface](../test_regr/JointEmbodiedAgentInterface/transfer/safety/PLACEMENT_EVIDENCE.md) documents how to bind readings. The isolated synthetic fixture used to exercise the CLI was excluded from both full replays.

## Evidence

* [Standalone episode comparison](standalone-comparison.csv) and [joint episode comparison](joint-comparison.csv)
* [Machine-readable comparison](summary.json) and [comparison script](compare.py)
* [Standalone log](standalone.log) and [joint log](joint.log)
* [Tests](tests.log) and [additional checks](latest-tests.log)
