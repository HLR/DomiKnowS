# VirtualHome evidence validation on gpu2

## Outcomes

Both standalone and joint EAI accepted 427 of 438 benchmark references. Eleven
failed the goal check. Safety selection retained 425, including all 207
VirtualHome references. The two safety exclusions were BEHAVIOR cleaning_high_chair
and making_tea. Selection allows pending evidence.

| Selected references | Baseline pending pairs | Previous reconstruction | This run | Plans still pending |
|---|---:|---:|---:|---:|
| EAI |445|287|287|182|
| VirtualHome |305|147|147|97|

A pair counts a plan and rule once. The 147 VirtualHome pairs cover 269 action
occurrences. Transfer compatibility accounts for 77 pairs (167 actions), fixture
sweep clearance 53 (85), power readiness 15 (15) and pour setup 2 (2).
No additional pair qualified for removal. The 158-pair reduction from baseline
depends on reconstruction assumptions already present in the previous profile.

## Physical replay and calibration

The headless Unity player ran on gpu2 in CPU containers. Of 207 full requests,
79 scripts completed, 122 were unsuccessful and 6 scenes could not be expanded
(850_1, 954_2, 996_2, 509_2, 562_1 and 750_2). Diagnostic prefixes completed
46 of 85 times. Six shorter runs completed separately. Prefixes do not change
full outcomes. Four incomplete full traces (201_1, 223_2, 383_1 and 856_1)
were excluded from motion analysis.

1. The inventory pins the player, assets, reset graphs and observer builds.
   The 28 trace sources with motion had 80 matching target comparisons to the
   earlier reconstruction. Repeatability cannot establish original offsets,
   hinge pivots or identity of substituted objects.
2. The observer records active and inactive shapes, fixed and late updates,
   and animated skin bounds. Across 65 operations, 175,824 comparisons checked
   avatar proximity. The interval screen uses endpoint bounds. Between-frame
   rotation, hand contact intent and complete physical coverage remain unproven.
3. Isolated Unity controls measured 11.772 m/s^2 sliding deceleration and
   bracketed breakaway force divided by weight at 1.2 to 1.3 for both 100 g
   and 1 kg test bodies. These are control results only. The original objects
   lack independently verified mass, inertia, center of mass and material data.
4. Of 24 sweeps, the static screen found 11 possible overlaps, four uncertain
   paths and nine bounded paths. Five bounded motions had no avatar candidate
   (190_1 actions 5 and 15, 487_1 actions 5 and 20, 341_1 action 3).
   Prioritize these for original hinge and collider measurements.
5. Of 41 transfers, 33 had possible external overlap and eight were uncertain.
   All had avatar proximity, which can include intended hand contact. Eleven
   of 19 synthetic placement trials found candidate releases. These depend
   on assumed payload properties and do not certify a continuous approach
   and stable release in the actual scene. Eight Bullet controls passed.
6. Of 252 requested motion operations, 54 came from full traces, five from
   prefixes and six from shorter replays. The other 187 need restored scenes
   or a controller capable of reaching the requested state. Physical preflight
   requires independent calibration bound to the exact scene, sampled collider
   and avatar coverage, verified carried geometry, and calibrated pair data for
   placements. A modified scene or diagnostic measurement cannot satisfy this
   gate. Power and pour checks require separate circuit and contents evidence.

## Reproduction

The gpu2 replay root is /home/auszok/experiments/eai_igibson_replay.
vh22 holds the replay observer. vh22build holds the analysis and control build,
profile.json, run_manifest.json and derived evidence. The two observer builds
are pinned separately. Raw traces live under virtualhome/reconstructed22,
virtualhome/bounded22 and virtualhome/control22. Preserve these outputs when
replaying. In a separate copy of the prepared replay root, export R, stage
the unity sources and job files under vh22, and run from there with the
existing player, Docker image, benchmark inputs and Python environment.

~~~sh
bash build.sh
seq 0 11 | xargs -P 12 -I% bash worker.sh % --v4
seq 0 5 | xargs -P 6 -I% bash worker.sh % --v4 --bounded
bash worker.sh 0 --v4 --control
zcat ../virtualhome/control22/1004_2.tsv.gz | grep -E '^(test|defaults|start)' > calibration.tsv
python materials.py calibration.tsv > materials.json
python collect.py .. --v4 > results.jsonl
python bench.py ../virtualhome ../vh16/ids16.json --v4 > model.json
python inventory.py ../virtualhome ../vh16/ids16.json items.json > run_manifest.json
python scan.py ../virtualhome/reconstructed22 items.json | grep '^{' > motions.jsonl
python scan.py ../virtualhome/bounded22 items.json | grep '^{' > prefixmotions.jsonl
python capture.py ../virtualhome/reconstructed22 items.json > intervals.jsonl
~~~

For separate observation and control builds pass the replay observation directory
as the final inventory.py argument. Generate profile.json with
domiknows.embodiedAgent.unity.reconstruction.audited_profile using the decoded
model.json, run_manifest.json and materials.json in that order. The tested
profile SHA-256 was 3b83c4d0d1294ee32b550c02a86f92b2b32626e64f04609aa3b15823e6e730d9.

From the repository root with the bundle files available, repeat for each mode.
Omit both vh options for the baseline.

~~~sh
python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay standalone standalone.jsonl --domain eai --profile safety-integrated --vh-reconstruction profile.json --vh-commands scripts13.json
python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay joint joint.jsonl --domain eai --profile safety-integrated --vh-reconstruction profile.json --vh-commands scripts13.json
python -m pytest -q test_regr/JointEmbodiedAgentInterface/transfer/safety test_regr/EmbodiedAgentInterface/test test_regr/JointEmbodiedAgentInterface/test/test_agent_framework.py -rs --tb=short
~~~

Regression results were 572 passed and 24 skipped for unavailable MuJoCo,
dm_control or VLABench registry dependencies. The bundle includes plan outcomes,
the prior action index checked against current pending pairs and commands,
and the motion screens. Blank screen columns mean no usable motion measurement.
