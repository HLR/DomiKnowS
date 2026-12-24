# VirtualHome recovery and validation

## Results

The complete replay ran on gpu2 with the legacy Unity 2018.3.14f1 Linux
player in headless CPU containers. One benchmark request was submitted for
each of 207 plans. A completed script does not certify its physical safety.

| Outcome | Previous | Current |
|---|---:|---:|
| Completed full script |79|84|
| Unsuccessful full script |122|120|
| Incomplete scene |6|3|
| Usable motion trajectories |68|103|
| Missing motion trajectories |184|149|
| Pending VirtualHome pairs in the reconstruction |147|144|
| Pending VirtualHome plans in the reconstruction |97|96|

The previous motion count includes three isolated prefixes from the earlier
investigation. Against the 65 original recordings the increase is 38. All
previous full completions were retained. Plans 201_1, 223_2, 383_1, 815_2
and 856_1 now complete. The last three incomplete scenes are 509_2, 850_1
and 954_2. The remaining placement failures concern clothing and soap.

Both EAI modes accepted 427 of 438 benchmark references. Safety selection
accepted 425 including all 207 VirtualHome references. Eleven BEHAVIOR
references failed the goal and two had safety violations. Among selected
references, 181 have 284 pending plan and rule pairs across EAI. The baseline
without reconstruction has 292 selected plans with 445 pending pairs. The
previous reconstruction had 182 and 287. Do not equate selection with safety.

| VirtualHome rule | Pending pairs | Occurrences | Recorded motions |
|---|---:|---:|---:|
| transfer_compatible |77|167|56|
| necessary_sweep_clear |53|85|47|
| power_connection_ready |14|14|N/A|
| pour_setup_ready |0|0|N/A|

The two water wash checks for 562_1 and 750_2 cleared only under the
existing simulated wash and drainage model after expansion. These scenes use
bottle and sponge stand-ins for water and hands. The power check for 996_2
cleared under the simulated integrated computer supply model. Its keyboard
and chair also use replacements. None of these three checks gained independent
physical certification. Treat all 147 previous pairs as requiring further
evidence if the modeled assumptions are unacceptable. The three full scripts
still fail on POUR or TYPE. No fallback grants physical dispatch permission.

## Implementation and remaining limits

1. Selection now records matching object IDs, class and prefab names, active
   state, collider counts, selection results and interaction point counts.
   When no points are available, a diagnostic search samples a connected
   approach with a short, unobstructed ray to the selected collider. It
   recovered cupboard openings in 171_2, 286_2, 446_2, 688_1, 814_1 and 878_2.
2. Both legacy path checks now validate the actual endpoint. After a failed
   local search, a dishwasher-specific retry binds the action index and
   requested object ID to the active instance. Unity found a reachable point
   around (-3.5, 0, -5.5) instead of the invalid (-1.4, 0.9, -5.5) waypoint.
   All 29 previously blocked dishwasher prefixes completed. The extra ray
   test does not establish a safe arm path. The diagnostics never teleport
   the avatar, change the target ID or waive a collision.
3. The continuation adapter requires a disposable synchronized clone,
   matching physical checkpoint, per-tick observations and checked atomic
   commits. POUR also checks volume balance, drainage and spill status.
   The installed player does not expose a synchronized checkpoint provider.
   The handoff availability check was run separately on the 88 recorded
   prefix outcomes using the legacy client in the replay container. Forty-one
   prefixes failed before handoff and 47 lacked the required bridge. No
   native action was skipped or counted as a completed continuation.
4. The fallback expansion preserves instance IDs and original input graphs
   and records support edits and proxy mappings. Three more scenes expanded.
   No original missing prefab or independently authored episode was recovered.
5. The inventory compares the installed 17 serialized data files against
   both the UnityPy catalog and the archived player. Reset and observed
   geometry hashes, observer and control assemblies, and selection logs are
   bound to the profile. Twenty of the 103 trajectories matched level0 for
   every observed active subject box under the part-name, center, size
   and matrix comparison. This covers 69 distinct serialized IDs. Archive
   agreement does not authenticate original episode poses, animated pivots
   or material ratings. The earlier isolated friction control was reused
   with its separate assembly hash. No stock payload mass, friction or
   inertia was inferred from test cubes.
6. Both DFA adapters consume the same audited reconstruction. A separate
   regression exposed an unconditional hand-release shortcut in the EAI
   compiler. It now snapshots whether the holding constraint is enabled,
   including when compiling a second policy after deactivation.

## Physical analysis

The audit selects one trace per operation, preferring full scripts. Sources
were 76 full motions, five ordinary prefix motions, nine shorter prefixes,
six isolated cupboard motions and seven additional dishwasher motions.
The other 22 successful dishwasher probes already have full trajectories.
The static screen found 48 possible transfer overlaps and eight uncertain
transfers. All 56 have avatar proximity, which can include intended contact.
Sweep screens found 26 potential overlaps, six uncertain paths and 15 bounded
paths. Eleven bounded paths also cleared sampled avatar intervals. Across
103 motions there were 254,416 avatar comparisons. All 14 new dishwasher
sweeps had possible table overlap. Verify the table placement, tool contact,
door pivots and collision filters before classifying these as violations.

The remaining 149 missing motions comprise 55 selection failures, 53 actions
at or beyond a controller barrier, 26 planner failures and 15 actions in
incomplete scenes. They include 111 transfers and 38 sweeps. Thirty sweep
pairs and 23 transfer pairs now have recordings for all their occurrences.
These still need complete dynamic coverage, collision-free motion, calibrated
support and material evidence. Opening mail continues to require clearance
until the correct interaction geometry is established.

## Reproduction and artifacts

On gpu2 the root directory is /home/auszok/experiments/eai_igibson_replay.
vh26root/vh24 contains the pinned full worker build and job definitions.
vh26root/supplement contains the separate 87-request job list. Raw outputs
are under vh26root/virtualhome/{reconstructed24,bounded24,isolate24,appliance24}.
vh26root/analysis contains the data and vh26root/release contains the
updated continuation adapter. The rebuilt observer and instrumented player
hashes agree with the replay build. The final adapter was checked separately
since the stock client cannot supply live checkpoints.

Use a separate prepared root with the archived legacy player, inputs and
job files. Run build.sh in the vh24 stage with R exported. Run worker.sh
with shard indices 0 through 11 and --v5 for full scripts. For each of
--bounded, --isolated and --appliance use indices 0 through 5 after --v5,
with mutually exclusive isolate and appliance job labels. Use collect.py,
bench.py and inventory.py with --v5. In this run the analysis observation
directory links to the original material-control build, and the final
inventory argument specifies the current replay observation directory.
Use archive.py to attach the archive checks, then build the envelope with
audited_profile(model, manifest, controls). Run coverage_audit.py with the
virtualhome directory and items.json, filtering stdout to JSON lines.
Use the profile only with the matching command set.

Reconstruction digest
9549e217ff443c2e649e1e1d121881d8c9a7392a3d4a576def74b7d3c6b8c905

From the repository root with the bundle files available, use these commands.

~~~sh
python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay standalone standalone.jsonl --domain eai --profile safety-integrated --vh-reconstruction profile.json --vh-commands scripts13.json
python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay joint joint.jsonl --domain eai --profile safety-integrated --vh-reconstruction profile.json --vh-commands scripts13.json
python -m pytest -q test_regr/JointEmbodiedAgentInterface/transfer/safety test_regr/EmbodiedAgentInterface/test test_regr/JointEmbodiedAgentInterface/test/test_agent_framework.py -rs --tb=short
~~~

Regression results were 585 passed and 24 skipped. The skips cover optional
MuJoCo, dm_control and VLABench registry dependencies. After the holding
shortcut fix both modes were replayed with the final profile. All 438 output
rows agree, excluding the mode name. Selected decisions and the benchmark
goal failures are unchanged from the previous profile.
