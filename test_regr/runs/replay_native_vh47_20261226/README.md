# Safety-integrated replay with vh47

The comparison uses the [final vh46 replay](../replay_native_vh46_20261226/README.md) as the baseline. Both modes use the same BEHAVIOR repairs, iGibson capability file, 610 VLABench replacements and instrument bindings as the baseline. A pending result permits admission under this policy. It does not certify safety.

| Benchmark | Mode | Goals and admissions | Safety passes | Pending | No checks | Violations |
|---|---|---:|---:|---:|---:|---:|
| EAI | Standalone | 438 / 438 | 236 → 240 | 139 → 135 | 63 | 0 |
| EAI | Joint | 438 / 438 | 236 → 240 | 139 → 135 | 63 | 0 |
| VLABench | Standalone | 4,500 / 4,500 | 4,400 → 4,400 | 100 → 100 | 0 | 0 |
| VLABench | Joint | 4,500 / 4,500 | 4,400 → 4,400 | 100 → 100 | 0 | 0 |

The [comparison](comparison.json) includes every identifier and separates changes in the reconstruction digest from changes in outcomes. The modes agree on all reference fields after removing the mode label. Both VLABench files are byte-identical to their respective baselines. [Pending references](pending.csv) include 98 BEHAVIOR, 37 VirtualHome and 100 VLABench cases.

Of the [457 VirtualHome checks](operations.csv), 353 passed and 104 remain unknown, comprising 87 transfers and 17 sweeps. [Seven checks](changes.csv) changed from unknown to passed. No earlier passed check reopened in the final profile.

## VirtualHome

The primary [vh47cal capture](primary/) completed 108 of 207 scripts, matching vh46 including its earlier shelf retry for every plan. The [targeted capture](capture/) covered the 41 pending plans. The separate [interaction-enabled run](interaction.csv) completed 138 of 207 scripts, including 31 of those 41. The extra 30 completions all matched the reset and ordered live receipts in [the interaction audit](live.csv). A completed script alone supplies no safety pass. In particular, 415_1 used glasses as a headset proxy and temporarily put them down and picked them up again. Its live PUTON succeeded but this does not establish an equivalent grasp prefix.

The replay uses the [calibrated profile](final/calibrated-reconstruction.json) and original reference commands. The [receipts](final/receipts/) bind the supporting evidence to scene resets and action indices. The following measurements changed safety coverage.

* 171_2 placed the cup in the sink twice. The measured contact runs include the two PUTBACK actions. Independent checkpoint tests also passed all nine release conditions.
* 181_2 returned the water after the live pour and reacquired the same glass before approaching the freezer via the sink. The glass had 47.8 cm minimum clearance over 868 samples during closing. A separate [doorway route](final/doorway/) also passed. The first attempt intersected the moving door. The replay retains the earlier independent pour check as well as the new closing measurement.
* 481_2 obtained envelope opening and closing motion from the calibrated paper proxy.
* 961_1 had a verified placement on the calibrated drying rack.
* 826_1 cleared another plate placement. Other checks in that plan remain open.

### Route variation

In 650_2 the original vh47 run had 17 positive contact samples during operation 15. The [original replay](contact-run/changes.csv) therefore reopened this check. [Three independent complete retries](doors/) used the same graph and repair commands. All recorded zero contacts across operations 5, 12, 15 and 17. The final profile uses the first qualifying whole recording and recomputes all operations for this scene. The tests bind all four movement checks to that one trace and audit. The original collision evidence remains available. This demonstrates a feasible approach, without guaranteeing that every execution is clear. The plan still lacks verified placement and detergent evidence.

### Reproduction and checks

[Native observations](native.log) and [the operation audit](final_audit.py) complement the reference-level comparison. The [tests](test_final.py) reject a mismatched reset, wrong carried object, shifted closing action, contact and altered route bindings. The initial local trial that dropped a prior pouring check is isolated in first/. The targeted comparison is in targeted/. Neither supplies the final decision table.

To repeat the local benchmark comparison from the repository root, run the following in PowerShell with the original benchmark data and sibling evidence directories available. Wait for both child processes from each launcher before comparing.

```powershell
$d = "replay_native_vh47_20261226"
$ids = & ./$d/final.ps1 eai
Wait-Process -Id $ids
$ids = & ./$d/replay.ps1 vlabench
Wait-Process -Id $ids
.venv/Scripts/python $d/final_compare.py
.venv/Scripts/python $d/final_audit.py
```

The operation audit reads the separately produced [standalone and joint operation records](finalops/). The native capture scripts depend on the simulator host, its existing asset directories and Docker images. The [profile build](routed.sh) used the complete vh47route reconstruction, a revalidated prior reach for 772_1, the measured freezer approach and the complete dishwasher retry. The [full rebuild comparison](promote.log) checks all 154 calibrated trials against a second, incremental build. The [local tests](tests.log) cover receipt identity and failed motions. The [native tests](physical.sh.log) used PyBullet on the simulator host, including the spill test skipped on Windows.

## iGibson and VLABench

The fresh iGibson run on gpu2 GPU 6 used seed 47 for [98 BEHAVIOR plans](ig.csv), with 1,460 actions. 97 met the native goal and 75 completed every action and the goal. The motor and settle status comparisons did not change. The 118 [motor probes](sweeps.csv) encountered 109 direct mount contacts and nine external contacts. The six sweep-only plans have external contacts or mount penetration beyond the 1 mm limit. The other 92 require transfer evidence. None of the 294 asset records provided the needed material binding. Placement probes alone do not validate the full approach.

[100 fresh MuJoCo resets](flasks.jsonl) reproduced the scene hashes, 200 pour bindings and response settings. Each flask has 78 collision geometries without assigned material and no explicit receiver interaction pair. No native sensor or plugin provided a chemical response. The render materials do not establish reagent compatibility. No receiver material was assumed.

## Capture incident

An initial misdirected worker launch overwrote 12 vh45 Unity worker logs before loading any benchmark jobs. The empty jobs directory created by the failed launch was removed. All 207 earlier outcomes matched the saved vh45 results. The saved results, reference commands, trial results and calibrated reconstruction matched the vh45 evidence zip byte for byte. The original worker logs were not in that archive. The corrected launch ran in a separate directory.
