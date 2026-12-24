# VirtualHome native checkpoints and EAI validation

The legacy Linux Unity player ran headless on gpu2 in CPU containers. Each of the 207
VirtualHome references was submitted. Only 85 scripts completed. The 119 unsuccessful
requests include 85 parser failures, 13 object selection errors, 17 general execution
failures and four visibility failures. Scenes 850_1, 954_2 and 509_2 failed expansion.
All 84 previous completions were retained. Plan 156_1 completed for the first time.
The 87 isolated, 29 appliance and nine bounded requests are separate diagnostics.

## Changes and limits

1. The Mono.Cecil hook wraps native actions and pauses the same Unity coroutine for
   one frame. It snapshots controller and scene state and checks for a stationary
   physics tick before resuming. Full requests produced 599 holds and 595 resumes
   across 89 plans. Four visibility failures stopped at the hold. These snapshots
   cannot restart a separate player or execute unparsed verbs.
2. The planner can defer visibility through a container only when both graphs
   confirm containment and the script includes a preceding OPEN. Execution checks
   live visibility with the container present. In the 55 previously failed probes,
   42 failed selection again, two failed general execution, ten failed live sight
   and one completed. A separate VH_REAPPROACH=1 build resampled navigation after
   opening for the ten visibility failures. No valid approach was found.
3. The native switch resolver looks for a unique enabled child HandInteraction
   with the same owner and an Open switch. No usable child replacement was found.
   The 28 affected isolated probes lack a usable native binding on the coffee maker
   (12), washing machine (11), CPU table (3), paper (1) or nightstand (1).
   Original authored controllers, pivots and interaction poses are still required.
4. Room correction uses agreement between original and expanded graph membership.
   It recovered 156_1-op6 and the corresponding full script.
5. The FCL screen reused nine prior Unity mesh recordings for 14 dishwasher
   operations. All 14 intersected the table at the reconstructed pose. Native
   collider overlap peaked near 98 mm. Moving the recorded trajectory 0.40 m
   along negative X gave 18.36 mm minimum sampled door-to-table separation.
   Conservative surrounding bounds still flagged a door, table, floor and loose
   items. No modified pose was applied or certified. The collision is real in
   this reconstruction. Original scene placement remains unverified.
6. Both EAI paths read the same audited reconstruction. It binds graph, player,
   assets, state file hashes and hold counts. Diagnostic motion never grants a
   safety pass. The profile includes existing modeled device and transfer assumptions.

## Replay results

Standalone and joint outputs matched on all 438 rows except for mode. The benchmark
accepted 427, with 11 BEHAVIOR goal failures. Safety selection retained 425 including
all 207 VirtualHome references. High-chair grasp eligibility and the tea task's
cutting setup blocked two BEHAVIOR plans. The baseline without reconstruction
had 445 pending plan-rule pairs on 292 selected plans. The audited reconstruction
had 284 on 181 selected plans. The exact unresolved set matches the prior run.

| VirtualHome check | Plans | Occurrences | Recorded motions |
|---|---:|---:|---:|
| Transfer compatibility |77|167|57|
| Fixture sweep clearance |53|85|47|
| Power connection readiness |14|14|N/A|

The 144 pairs span 96 plans. There are 104 usable motion records out of 252
requests, up from 103. The additional record is 156_1 operation 6. Of these
records 77 came from full runs, five from prefixes, nine from bounded runs,
six from isolated runs and seven from appliance probes.

## Reproduction

The gpu2 root is /home/auszok/experiments/eai_igibson_replay. The original build
and job inputs are in vh28. Use worker.sh with shard IDs 0 through 11 and --v6.
Use IDs 0 through 5 with --v6 followed by --isolated, --appliance or --bounded.
The worker reuses existing results. Use an empty output tree for a fresh run.
The separately compiled rerouting probe is in vh28route. The analysis directory
vh28analysis holds collect.py, bench.py, inventory.py, archive.py and coverage_audit.py
outputs. The placement screen used placement_search.py ../virtualhome/diagnostic27
sweeps.json with the vh27 mesh libraries. Raw state and audit files remain under
virtualhome/reconstructed28 and sibling probe directories.

Local regression suites covered transfer/safety, EmbodiedAgentInterface/test and
test_agent_framework.py. 587 passed and 24 skipped for unavailable MuJoCo,
dm_control or the simulator registry. The Unity build ran 64 controller contract
checks. Run framework_replay for standalone and joint with --domain eai --profile
safety-integrated, then repeat with --vh-reconstruction profile.json --vh-commands
scripts13.json. The validation bundle includes all four outputs.
