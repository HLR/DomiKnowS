# Shared transition verification, 26 December 2026

The benchmark-compatible CPU replay checked supplied reference plans through EOS. It did not run trained policies or physical simulators.

| Domain | Standalone | Joint | Changed verdicts | Changed recorded states per mode |
|---|---:|---:|---:|---:|
| EAI | 427/438 | 427/438 | 0 | 1/4,689 |
| VLABench | 4,500/4,500 | 4,500/4,500 | 0 | 0/10,770 |

Both EAI modes accepted 338/338 VirtualHome and 89/100 BEHAVIOR plans. The same 11 final-goal failures occurred at the same positions. In VirtualHome 31_1, operation 24 requests putobjback(sponge_1002). The old state released bowl_1001 from the left hand. The new state retains it. See [old](releasebefore.log) and [new](release.log) single-episode checks.

The VLABench plans span 45 tasks. Their operation-sequence hashes match the previous visual run. The two archived result sets agree with this run. Transition fingerprints cover positive and negative facts, holdings, milestones and performed operations. Placement provenance is new metadata and is excluded from fingerprint comparisons.

## Semantic checks outside replay

* EAI had 3,100 matches across 3,350 synthetic transitions. All 250 changes preserved the unrelated hold when the selected hand was empty or lacked the requested source. These cases include incomplete arguments. The known-empty trajectory for cleaning_stove fails its last source check, while the corresponding benchmark observation leaves the left hand unknown.
* VLABench had zero differences across 11,125 ordinal, operation, completion and articulation cases plus 2,627 poker, physics and evidence cases. The visual replay contained none of the last three selection or evidence blocks.
* The combined regression logs contain 325 distinct passes and one optional live-simulator skip after reruns. The initial mixed run had a manifest failure during editing and a genuine repeat failure. Both passed on the updated EAI and joint suite. The live articulation test requires VLABench simulator assets and an opt-in flag.

## Evidence and reproduction

[Per-task comparison](task_id.json) · [Per-episode comparison](episode_id.json) · [EAI effects](eai_semantic.json) · [VLABench checks](semantic.json) · [Additional comparisons](differential.json) · [Test outcomes](tests.json)

From the repository root, run `python -m replay_shared_effects_20261226.compare` and `python -m replay_shared_effects_20261226.verify` to recheck the saved evidence. The comparison uses the standalone and joint EAI files ending in receipts.jsonl and the VLABench rows of standalonevlabench.jsonl and joint.jsonl. It joins unique IDs to the pre-change trace and the archived benchmark outputs. The EAI-only reruns supersede the earlier EAI rows in joint.jsonl.
