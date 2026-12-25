# VirtualHome evidence profiles on gpu2

Both standalone and joint EAI safety planning accept a validation envelope as the `vh_reconstruction` resource. Both use the same scene hash check and provider in `reconstruction.py`. The loader accepts older unscoped inventories for compatibility. The replay CLI requires the selected scope and the envelope scope to match. Use the complete name in both arguments.

| Scope | Evidence available to planning |
| --- | --- |
| `original-benchmark` | Existing independent EAI observations and benchmark facts. The provider withholds all reconstructed measurements, including modeled power controls and metering fixtures. |
| `calibrated-reconstruction` | Same underlying benchmark checks plus the audited control and metering models, with bounded cupboard motion for the exact represented scene and action prefix. Omitted original objects remain absent in this model. |

Neither scope supplies a robot dispatch authorization. The digest protects against mismatches and accidental changes. Only load envelopes from trusted replay jobs. A graph can pass the benchmark while a physical predicate remains unknown.

## Results for run vh34

The primary result uses the original explicit command sidecar. Each profile was evaluated with the standalone and joint DFA. The two paths agreed for all 438 EAI references. Both profiles accept 427 references under benchmark semantics and select 425 under safety-integrated planning. All 207 VirtualHome references are selected. Unknown evidence remains pending under that policy.

| Pending plan and rule pairs | Original benchmark | Calibrated reconstruction |
| --- | ---: | ---: |
| Transfer compatibility | 77 | 77 |
| Fixture sweep clearance | 53 | 49 |
| Power connection | 155 | 12 |
| Pour setup | 20 | 0 |
| VirtualHome total | 305 | 138 |
| VirtualHome plans with pending checks | 207 | 96 |
| All selected EAI references, including 140 BEHAVIOR pairs | 445 | 278 |

The former 142-pair result already used modeled power and pour evidence. The 305-pair original benchmark result excludes those assumptions. All four changes from the previous 142 are cupboard openings at index 3. Plan 171_2 omits two original objects, 814_1 omits 13, 878_2 omits two and 446_2 omits 13, including bandages and a coffee filter inside the cupboard. The calibrated result applies only to the smaller reconstructed inventory. All four plans still have transfer checks. Openings in 286_2 and 688_1 also qualify, but those plans still require a freezer opening and a cupboard closing respectively.

The six qualified openings each matched all 18 historical boxes. The maximum initial corner error was 0.000707 mm, rounded up. Each recorded 272 skin and door comparisons with zero intersections. The smallest measured gap to represented external obstacles was 54.22 mm. Across the 85 requested sweep operations, 55 had measured motion and 34 had at least one sampled skin and box intersection. These remain diagnostics. The transfer audit found no explicit physics material or attached mass on any of the 93 payload and 1,870 receiver binding entries in its 91 trace and operation combinations.

All 207 full resets expanded. Exactly the same 87 complete Unity scripts succeeded as in vh32. Of 120 unsuccessful scripts, 86 failed parsing, 17 were marked impossible, 13 failed selection and four lacked a visibility observation. Supplemental completions were 19/87 isolated, 29/29 appliance, 9/9 bounded and 9/80 extra. These 205 attempts are separate from full-script success.

The compact-label control run left one additional pour pending in 755_2. The reference explicitly pours water into the saucepan while both pasta and water are held. Supplying the original commands disambiguates the source. The calibrated count changes from 139 to 138 with this input. Both controls and primary results are archived separately.

The Windows regression run passed 669 tests with four VLABench dependency skips. Focused tests passed 20/20 on Windows and gpu2. The Unity build passed 64 controller contract checks. A second build from raw traces reproduced both profile envelopes byte for byte.

## Geometry and uncertainty

The source is [VirtualHome TestScene from commit cb14658](https://github.com/xavierpuigf/virtualhome_unity/blob/cb14658c2ff0585c762d2c80913c0bb2db9ce13d/Assets/Story%20Generator/TestScene/TestScene.unity). Save the unmodified raw file as `first.unity`. The importer checks its SHA-256 digest and reads enabled non-trigger box components with resolved transform chains. It composes parent translation, quaternion rotation and scale without estimating any scene alignment. It compares all eight oriented corners against the initial Unity collider pose. An ambiguous path suffix supplies no match.

The cupboard test requires the 18 distinct historical boxes in Kitchen_cabinets_08 to agree within 10 micrometres, with both moving components identified. The historical corners are propagated through the measured door poses. The external clearance test reserves a 1 mm margin plus twice the observed corner error and requires the smallest sampled gap to exceed the largest step plus that margin. It also checks the interval screen, the avatar envelope and skin samples, controller completion and closed-to-open transition. Missing collider coverage, external dynamic bodies, inconsistent resets, contact, and mismatched action histories prevent promotion. The model covers represented obstacles only. It makes no claim that the original missing objects would be clear.

The evidence is measured at the restored scene reset with its recorded omissions. This is a geometry comparison and trajectory replay. No commercial model pack was imported into the Unity player. A replay of an opening cannot certify a close, another appliance or a carrying approach. A remaining unresolved operation keeps the corresponding plan and rule pair pending.

## Reproduction

The gpu2 stage is `~/experiments/eai_igibson_replay/vh34`. The isolated cupboard prefixes ran first with `worker.sh <worker> --v9 --isolated`. The full scripts used 12 headless CPU workers and the supplemental batches used six each. The two profiles share the physical records so their comparison does not conflate evidence policy with variation between Unity runs.

From the populated stage, `bash rebuild_profiles.sh` verifies the archive, regenerates the instrument summaries and produces both envelopes from completed traces. The inputs include the 207 scene identities, reference scripts, prior operation requests, the archived player catalog, the standalone control trial, and the historical Unity scene. Raw Unity traces stay on gpu2.

From the repository root run the following with DIR set to the evidence directory and MODE set to standalone and then joint. This runs the two profiles over the same original command inventory. The command sidecar is important when an agent holds two objects.

```text
python -m test_regr.JointEmbodiedAgentInterface.utils.replay_vh_profiles MODE DIR
python -m domiknows.embodiedAgent.unity.compare_profiles DIR --explicit
```

The comparison verifies the identities and decisions of all 438 rows in each run, creates plans.csv and checks.csv for VirtualHome, and lists the cupboard evidence in cupboards.csv.

For one scope, use `python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay MODE DIR/SCOPE-MODE.jsonl --domain eai --profile safety-integrated --vh-validation SCOPE --vh-reconstruction DIR/SCOPE.json --vh-commands DIR/scripts13.json`. Replace SCOPE with the desired table entry. Omit the command sidecar only for a separate experiment using compact action labels.
