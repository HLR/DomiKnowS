# Safety-integrated replay of 438 repaired EAI references

| Configuration | Goals accepted | Admitted | Safety passed | Pending | Violations | No checks |
|---|---:|---:|---:|---:|---:|---:|
| [Previous](../replay_eai_controller_20261225/README.md) | 438 | 437 | 212 | 162 | 1 | 63 |
| Updated iGibson only, both modes | 438 | 437 | 212 | 162 | 1 | 63 |
| [Updated standalone](current-standalone.jsonl) | 438 | 437 | 218 | 156 | 1 | 63 |
| [Updated joint](current-joint.jsonl) | 438 | 437 | 218 | 156 | 1 | 63 |

The planner admits pending references. Six VirtualHome plans gained complete safety evidence. Freezer openings cleared 152_2, 298_2, 600_1, 609_2 and 703_2. The dish soap transfer cleared 746_1. See the [case ledger](current-cases.csv) and [mode comparisons](comparison.json).

| Pending rule | Previous | BEHAVIOR | VirtualHome | Updated |
|---|---:|---:|---:|---:|
| Transfer compatibility | 146 | 91 | 53 | 144 |
| Fixture sweep | 95 | 52 | 24 | 76 |
| Power connection | 7 | 7 | 0 | 7 |
| Cutting setup | 5 | 5 | 0 | 5 |
| Heating | 1 | 1 | 0 | 1 |
| Distinct pending plans | 162 | 97 | 59 | 156 |

Counts overlap across rules. The violation also lacks transfer evidence and is excluded from pending totals.

## Evidence and limits

* [Native iGibson capture](cut.py) ran five BEHAVIOR scenes on gpu2. Each of the 17 slice attempts had a held object with the native Slicer state. The [binding](bind.py) imports only reset capabilities. The replay still checks which tool is held. Only 13 action prefixes completed successfully because two unfreeze operations failed in preparing_salad. No prefix-dependent measurement from those failed sequences was used. BEHAVIOR changes the sliced state without measuring the blade path. Over 60 physics steps the released strawberry and peach moved up to 23.2 and 21.3 mm, respectively. Neither gave a reliable stability witness.
* The remaining violation is the right-hand grasp of chaise_longue_1 at zero-based index 4 in rearranging_furniture. The 9.07 kg body is ineligible for native assisted grasp. The [side-grasp search](chair.log) tested 42 collision-free starting poses. The [longer lift](retry.log) tested another 34 valid poses, including the eight best original positions. Maximum center rise reached 72.1 mm, but every retry retained external contact. No sustained free lift was observed. These bounded trials used a prepositioned hand and native finger motors. They do not prove impossibility.
* Of the 97 pending BEHAVIOR plans, 91 lack independent pair fit and material evidence. For the other six, all 12 opening and closing operations had initial overlap in the [previous motor probes](../replay_eai_followup_20261225/mechanics.jsonl). Ten involved the same articulated body and two involved another body. Mount contact alone does not establish a safe sweep.
* The concurrent vh41 run on gpu2 supplied the [calibrated Unity archive](calibrated-reconstruction.json). Its command file is byte-identical to the previous run. Across [225 matched trials](trial-results.jsonl), 34 sweeps and two transfers gained support in [25 plans](changes.json). No trial dropped from pass to unresolved. The transfers were pouring water into a glass in 181_2 and putting dish soap back at the sink in 746_1. A trial gain can leave other operations in that plan pending.
* [Native Unity script statuses](results.jsonl) did not change across 207 scripts. Of the 65 previously pending VirtualHome references, 24 completed and 41 were unsuccessful. All 36 absent checkpoint motion files belonged to unsuccessful prefixes across 17 plans. No corresponding motion file existed in another capture directory. Other gaps include missing dispenser and filter components, unverified clothing materials and incomplete scripts. Calibrated reconstruction does not imply native script completion.

## Verification

Run [run.ps1](run.ps1) from the repository with the local virtual environment to repeat both configurations against saved evidence. [Comparison](compare.py) requires 438 distinct matching IDs and identical standalone and joint rows apart from mode. [Diagnostics](diagnostics.py) checks unchanged goal decisions and violation details. The focused suites produced 98 passes and two skips because dm_control and PyBullet were unavailable in the local Windows environment. The iGibson experiments ran remotely with PyBullet.
