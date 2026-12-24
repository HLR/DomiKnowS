# VirtualHome fixture validation on gpu2

Both standalone and joint EAI accepted 427 of 438 benchmark references and selected
425 under safety enforcement, including all 207 VirtualHome references. Decisions
matched row for row apart from mode. Eleven BEHAVIOR references failed goals. High-chair
grasp eligibility and tea preparation blocked two further BEHAVIOR references.
The audited reconstruction is opt-in. Baseline selection without it has 445 pending
plan-rule pairs across 292 selected plans. The reconstructed run has 282 across
181 selected plans, down from 284. This run did not rerun BEHAVIOR physics.

## Accounting for the 144 prior VirtualHome checks

The replay left 142 pending pairs across 96 selected plans. Only power checks in
850_1 and 954_2 changed. Their original and expanded states say PLUGGED_IN. The
existing simulated isolated control model supplies the voltage and dryness inputs.
Neither washer executed a full script. These two changes are model-dependent.
No new independent physical safety certificates were obtained.

| Rule | Prior pairs | Pending | Operations | Recorded motions |
|---|---:|---:|---:|---:|
| Transfer compatibility |77|77|167|61|
| Fixture sweep clearance |53|53|85|55|
| Power readiness |14|12|14|N/A|

The checks.csv ledger reports every original pair, its operation indices and blockers.
operations.csv covers all 266 occurrences. Motion records count diagnostic trajectories.
The measurement requirements in qualification.py still apply to all affected assets.

* Transfer checks lack original pair ratings, fit or independent material calibration.
  The installed 17-file inventory has no authored PhysicMaterial records. Generic friction
  controls do not establish payload mass, contact materials, inertia or receiver ratings.
  106 transfer occurrences lack a usable trajectory.
* Thirty sweep occurrences lack usable motion. The other 55 lack independent reset
  and whole-motion clearance evidence. Of those, 32 have possible avatar contact
  and 13 have a dynamic obstacle outside the static screen. These sets overlap.
  Avatar bounding-volume candidates alone cannot prove a collision.
* Eleven floor lamps use table-lamp substitutes and the electrical outlet uses a
  remote-control substitute. Neither the source state nor the substituted assets
  establish whether an original device requires a cord and is connected.

## Physical runs

The headless legacy Unity player ran on gpu2 using CPU containers. All 207 scenes
expanded after diagnostic repairs, up from 204. Full script completions increased
from 85 to 87 with 327_2 and 650_2. All previous completions were retained.
The other 120 full requests comprise 86 parser failures, 13 object selection
failures, 17 general execution failures and four post-open visibility failures.
205 scenes were marked modified. Native geometry and pose changes are diagnostic.

The worker executed 87 isolated probes, 29 appliance probes and nine bounded
requests. Twelve of 54 previously blocked operation prefixes completed, leaving
42. All 104 prior motion records were retained and 12 added. Of 116 usable
trajectories, 88 came from full runs, five from shorter prefixes, ten from
isolated probes, nine from bounded scripts and four from appliance probes.

* Four native coffee-pot lids rotated 90 degrees. The controller belongs to pot
  291 and power remains on machine 290. The recorded operation mapping skips
  the inserted FIND. Coffee-maker and proxy overlaps remain under review.
* At the measured legacy kitchen anchor the diagnostic fixture rotated 180 degrees
  and moved 5 cm in X and 20 cm in Z with its available contents. Group membership
  and missing objects are recorded. The layout hook runs at selection, after
  expansion. The pre-script graph alone does not capture that change.
  All 14 previously intersecting dishwasher sweeps moved about 50 degrees without
  reported external mover overlap. This does not certify continuous clearance.
* Where a source dish was simultaneously on an external support and inside its
  destination, the replay retained the support when pickup preceded placement.
  All eight affected dishwasher probes completed.
* Failed laundry scenes stage proxy garments on available supports. The native
  washer lacks an opening controller and the player cannot parse PUTOff.
  Worn garments in 509_2 were staged on the bed for diagnostics only.
* 816 formerly omitted static obstacle instances across 116 traces were screened
  using conservative outer bounds. Signed bench sizes and zero-scale planar
  meshes no longer disappear from the static screen. One reactivated display
  required projecting the original mesh vertices. The screen does not promote
  a modified trace or replace a missing dynamic or avatar certificate.

## Verification and reproduction

The expanded regression suite passed 611 tests with four VLABench-only skips.
The isolated dependency directory supplied MuJoCo and dm_control. The unextended
environment passed 591 with 24 skips. The Unity build ran 64 controller checks.
The deployed observer and patched player assembly matched the tested binaries.

The gpu2 root is /home/auszok/experiments/eai_igibson_replay. The vh30 directory
contains the worker, source, validation and pinned build. Use worker.sh with --v7
and shards 0 through 11, then shards 0 through 5 for each of --isolated,
--appliance and --bounded. Use fresh output directories to avoid cached results.
The initial 207 runs remain under virtualhome/reconstructed30. The three expansion
retries are under virtualhome/laundry31. vh30analysis/batch links each plan to
its final result. The combined fallback is included in the deployed validator.
Run collect.py, bench.py, inventory.py and coverage_audit.py with --v7.
The final static screen is final.jsonl. angles.jsonl checks native action markers.

Run framework_replay in each mode using --domain eai --profile safety-integrated
with --vh-reconstruction profile.json --vh-commands scripts13.json. The two
verified JSONL files contain the results. Rebuild the ledger using
python reconcile.py VALIDATION_DIRECTORY VALIDATION_DIRECTORY/prior.csv.
