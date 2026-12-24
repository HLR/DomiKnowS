# VirtualHome controller and collision validation

## Results

The standalone and joint compilers used the same evidence provider and agreed on
438 decisions. Both accepted 427 references at the benchmark level and 425 with
safety selection. All 207 VirtualHome references were selected. Selection can
retain unknown evidence. Neither selection nor script completion certifies safety.

| Selected plans | Baseline pairs | Previous reconstruction | Updated reconstruction |
|---|---:|---:|---:|
| All EAI |445|289|287|
| VirtualHome |305|149|147|

The updated reconstruction has 97 VirtualHome plans with outstanding evidence.
Only the power checks in 622_1 and 670_2 changed. In this scenario the integrated
computer supply is independent of the keyboard and mouse connectors. Plug changes
on the same circuit or with unknown wiring still invalidate the assumption.
The profile digest changes when the circuit mapping changes.

The full headless Unity run on gpu2 completed 79 scripts, returned 122 unsuccessful
and failed to expand 6 scenes. The latter were 850_1, 954_2, 996_2, 509_2, 562_1
and 750_2. Placement seed retries did not recover them. Failed-script traces
223_2, 383_1 and 815_2 were discarded for invalid pose records. A phone animation
stalled in a diagnostic prefix. The validation bundle uses separate reruns for
180_1 and 429_2. The original shard eventually returned the same full-script
outcomes. The independent model hashes and motion measurements matched.

For 85 unsuccessful scripts an additional prefix was submitted before the first
unsupported action, or before the known broken phone grab. 46 prefixes completed.
Another six bounded runs recovered cabinet and placement motions. Prefix results
are always separate from full-script outcomes.

## Evidence boundary

Observer.cs captures disabled poses, dimensions, readable mesh vertices, triangle
indices and parent identifiers. scan.py reconstructs Bullet shapes and queries
signed distances against the recorded static subset. Concave moving payloads are
bounded with convex hulls. Their overlaps require narrow-phase verification.
The gap test bounds travel with translation plus radius times rotation angle for
each interpolated segment. It assumes linear translation and shortest-arc rotation.
It does not bound an unseen stock animation or dynamic obstacles.

| Motion | Overlap | Inconclusive | Bounded on static subset |
|---|---:|---:|---:|
| Transfer |33|8|0|
| Sweep |11|4|9|

The screen includes unassigned obstacles. It excludes same-owner geometry and
the receiver from the external distance, while logging their penetrations.
Each of the 65 motion records has missing and dynamic geometry. No diagnostic
output becomes a positive or negative safety fact. Among 252 outstanding motion
operations, 187 have no usable motion trace. The 130 plan-rule pairs count each
rule once per plan, regardless of how often the operation occurs.

The ten freezer openings encounter counter geometry at approximately five
degrees with peak modeled penetration near 66 mm. Toilet 323_2 intersects
shower geometry by about 9 mm. alignment.py requires independently verified
pivot, collider, asset and neighboring installation data on a disposable clone.
Those measurements were unavailable. No geometry offsets were applied.

The surface trials found 11 possible release poses across 19 tested PUTBACK
operations. Trials use a 100 g rigid box, friction coefficient 0.4, assumed
material compatibility, one second of gravity and a minimum 25 stable samples
at 240 Hz. They cannot establish source material, actual mass, approach safety,
inside versus on-top semantics or support on the original asset. The 16 PUTIN
movements recorded as PUTBACK remain unresolved.

## Reproduction on gpu2

Use a fresh output directory for each run. Stage this directory as vh20 with
the same Mono dependencies as vh18. Export R to the experiment root and activate
the replay environment. The v3 command selects the expanded telemetry protocol.
The model retains the v2 fixture semantics and is identified by its digest.

    cd "$R/vh20"
    bash build.sh
    seq 0 11 | xargs -P 12 -I% bash worker.sh % --v3
    seq 0 5 | xargs -P 6 -I% bash worker.sh % --v3 --bounded
    python collect.py .. --v3 > results.jsonl
    python bench.py ../virtualhome ../vh16/ids16.json --v3 > model.json
    python controls20.py
    python scan.py ../virtualhome/reconstructed20 items.json | grep '^{' > final.jsonl
    python scan.py ../virtualhome/bounded20 items.json | grep '^{' > bounded.jsonl

The validation archive supplies items.json and prefixjobs.json. The latter
contains only diagnostic limits. Neither file is a planner input. Use the
framework_replay commands from README.md with model.json and scripts13.json
for both modes. Raw recordings remain on gpu2 under virtualhome/reconstructed20,
virtualhome/last20 and virtualhome/bounded20.

## Native preflight

Session routes clients implementing clone_for_preflight through preflight.run.
Such a client must return a disposable, exact-state clone exposing the original
manifest, controller selection and synchronized samples. Every tick must cover
all colliders and reviewed contacts. The adapter stops the controller on exit.
Calibration checks then validate fixture endpoints, mount identity, measured
materials, receiver occupancy and release evidence. The standard controller
certification runs before facts reach either DFA. The legacy player does not
supply this exact clone interface or an independently verified asset manifest.
The live controller path was tested using controlled adapters only.