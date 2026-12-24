# VirtualHome Unity observation and preflight

The legacy observer records physical activity in the Linux player. It does
not certify a script. Comparator inputs are the original EAI graph and script.
A successful expansion verifies the graph signature only. The original data
lack reset transforms, collider identities and calibrated device readings.

## Reproducing the gpu2 run

Use an isolated staging root with the legacy VirtualHome 1.0 player, its client,
catalog.txt and inputs under virtualhome/, the pending294.json job list and the
local Docker image pinned in worker.sh. Use fresh output directories for each
new dataset or player version. Existing plan JSON files are treated as finished.
Stage the files in this directory under $R/vh12 with Unix line endings.
The Mono compiler, runtime and Mono.Cecil 0.11 are extracted under vh12/deps.
The original managed assembly is hash checked. Only the container sees the
two overlay assemblies. Do not run a Unity Editor build against this player.

```bash
export R=$HOME/experiments/eai_igibson_replay
cd "$R/vh12"
python stage.py "$REPO" "$R/virtualhome"
bash build.sh
seq 0 11 | xargs -P 12 -n1 bash worker.sh
python collect.py .. > results12.jsonl
seq 0 11 | xargs -P 12 -n1 bash worker.sh --prefix
python collect.py .. --prefix > prefix_verified12.jsonl
```

The prefix pass retains the full scene and executes only actions preceding
the first unsupported verb. It never advances past a failed step. For a new
runtime, extensions.execute_extension takes a verb-specific controller, an
isolated clone synchronized to the operation, and a finite step budget.
The legacy player has no such controllers. Results are diagnostic only.
Do not replace missing objects with similar meshes. Install only assets with
verified original identifiers via virtualhome.restore_prefabs and recheck
all nodes, edges, transforms and collision geometry.

## Binding both EAI modes

Supply physical_instruments in episode resources with scene_sha256,
modified set to false and unity containing client, manifest and optional
calibration. The trusted manifest maps canonical decimal instance IDs to
entity, asset_id, collider_id and transform. It must cover the EAI entities.
The client's physics_preflight must return the same manifest, modified flag,
request and raw measurements. Use controller.certify for selected motion
with verified travel bounds and contact classifications. Sensor readings
require binding to the exact request, modified set to false and calibration_id.
Supply a trusted calibration with scene_sha256, manifest_sha256 from
session.digest, calibration_id and instruments keyed by the digest of
[rule, action, subject, destination]. Static ratings and material constants
must be separate from live readings. See measurements.py for units and
test_unity_instrumentation.py for a complete meter example.

An observation stream is insufficient for this API. Physics overlap queries
include reset and support contacts, can omit nonconvex pairs and give no
positive separation bound. Transform ancestry can assign avatar parts to a
room. A trace ending does not imply the original goal was satisfied.
Never import observed reference results as preflight measurements.

## Guard-prefix validation

Use fresh output directories. With the staged modules above and the
per-operation audit CSV, run the following from the build directory.

```bash
python requests_from_audit.py steps.csv > "$R/virtualhome/requests14.json"
seq 0 11 | xargs -P 12 -I '{}' bash worker.sh '{}' --full
python collect.py .. --full > full14.jsonl
seq 0 11 | xargs -P 12 -I '{}' bash worker.sh '{}' --checks
python results.py "$R/virtualhome/checks14" "$R/virtualhome/requests14.json" > results14.jsonl
python requests_from_audit.py results14.jsonl --retry > "$R/virtualhome/short14.json"
seq 0 11 | xargs -P 12 -I '{}' bash worker.sh '{}' --short
python results.py "$R/virtualhome/short14" "$R/virtualhome/short14.json" > shortresults14.jsonl
```

The two prefix passes keep every scene reference and stop at the last
requested operation or the first missing action. A marker requires an exact
line and verb match, successful script result and end boundary. A PUTBACK
marker at a PUTIN step does not verify insertion. Results remain diagnostic.

## Extension and measurement interfaces

ActionDriver.cs and UnityRig.cs compile to Actions.dll. The driver sequences
16 verbs and stops on a missed deadline, lost tracking or forbidden contact.
TestDriver14.cs tests the state transitions with controlled feedback.
To execute inside a custom Unity player, dispatch each new parser verb to
UnityRig.Begin at the correct operation. BindScene must resolve targets,
configure the avatar IK and reset the sensor channels. The animator needs
states named Base Layer.VERB.motion for every phase of its recipe.
ReadSensor must read the corresponding measured state from the active clone.
CommitState must verify its operation and persist the effects before Finished
resumes the script. Discard clones on failure. The legacy executable lacks
these bindings, so the standard workers never load Actions.dll.

restore.restore checks the independent graph and bundle digests, per-instance
metadata and exact clone export before returning a client. Use that returned
client in the episode's Unity session. The caller owns its lifetime.
No original bundles ship with this module.

For calibrated analog inputs, supply channels with range, positive gain,
offset and absolute error in output units, and matching raw values from the
client. Each output interval is gain times reading plus offset with the error
applied in both directions. Motion calibration requires a distance_error_m
and moving and obstacle entries containing speed_m_s, angular_rad_s and
radius_m for independently bounded point travel. Bounds must cover the whole
interval. The avatar wearable mode expects subject and character as the pair,
the attachment site, its availability, bounded body and opening measurements,
material compatibility, and a verified motion trace with held and worn states.
GeometryControl.cs is a separate synthetic test for aligned unit boxes.
No calibration from that test is transferable to arbitrary scene assets.

## Native rig and sensor bindings on gpu2

The isolated build uses the installed Assembly-CSharp-firstpass.dll for
RootMotion.FinalIK. Never redistribute player assemblies or asset bundles.
Source and control runs are staged in vh15 on gpu2. The normal diagnostic
observer build has no control hooks.

For an instrumented player with a script dispatcher, create a NativeBindings
instance for the exact operation, verb and ordered instance IDs. Supply a
lookup from the current EnvironmentGraph and an operation commit function
that verifies the resulting graph. Attach UnityRig to the active humanoid,
set its avatar and Finished callback and call BeginNative. A new clone must
be discarded on any failure. A successful control callback is not a guard fact.

AddMotion binds each phase from ActionDriver to a qualified Animator state,
a FinalIK effector with an authored goal transform, or a scene actuator.
The latter must operate an actual grasp, joint or device. Effector poses use
smooth interpolation in world coordinates. NativeReach checks position and
orientation after the solve. NativeSignals.Install binds the per-verb feedback
conditions. Supply one synchronized Frame per physics step and reject stale,
unmeasured or invalid channels. Frame.Matches must check reset and prefix
identity, tick freshness, operation and targets. Never use a default false
reading for a missing sensor. UnityRig subscribes to solver post-update,
rejecting a second fixed step without a solver observation.

These scene-specific inputs are still required.

| Action | Motion and actuator | Required feedback |
|---|---|---|
| DROP | Release a held body | Loss of grasp, support and settling time |
| LIE | Align hips, torso and limbs to a support | Supported lying pose |
| SLEEP | Maintain a seated or lying pose without an object argument | Timed supported dwell |
| PLUGIN | Align plug, insert and release | Socket identity, engagement and continuity |
| POUR | Aim, tilt, meter flow and return upright | Source loss, gain, drainage, spill and dose uncertainty |
| PULL | Grip, displace toward the actor and release | Signed travel and grasp |
| PUSH | Reach, press and retract | Contact, actuator travel and clearance |
| TYPE | Reach key, press and retract | Key hit, device acknowledgment and clearance |
| PUTON and PUTOFF | Attach or remove at a named avatar site | Grasp, attachment and occupancy |
| RINSE and WASH | Supply water, rinse or wash, drain | Exposure, residue, soil and drainage |
| SCRUB and WIPE | Contact, stroke and withdraw | Tool identity, travel, stroke count or surface result |
| SQUEEZE | Compress a held dispenser and release | Source loss and cessation of flow |

RigInventory lists loaded player components and avatar clips. ReachControl
runs numerical effector solves on both wrists. KeyControl uses a synthetic
button, a wrist sphere and an obstruction in an isolated player. Its threshold
is a button test only, never a keyboard acknowledgment or appliance reading.
SignalControl checks registration of channel names, not sensor availability.
The production player does not dispatch the extra verbs. Missing physical
inputs or motion assets require an explicit unsupported result.

## VirtualHome reconstruction v2

The profile is optional and isolated from real dispatch. It uses the original
logical reset and a separate reconstructed physical scene. A successful reset,
a completed script and a verified safety condition are distinct outcomes.

1. Supply full scripts as a JSON object mapping task IDs to arrays of commands
   with --vh-commands. Both EAI DFA configurations and their safety audits bind
   PUTIN, PUTBACK and POUR to a held instance and check its destination. The
   ordinary compact decoder receives no reference script. No future command
   is used as a planning goal.
2. Observer.cs logs pose and scale while carried colliders are disabled. The
   secondary box query is diagnostic. A missing penetration report provides
   no signed lower bound. motion.py joins the command ID with the actual Unity
   marker and keeps aliases visible. A PUTBACK cannot prove insertion.
3. For an instrumented preflight, calibration.convert accepts placement or
   fixture constants alongside motion limits. A placement pairs exact instance
   IDs with materials, measured occupancy, release and support. A fixture binds
   the moving link, fixed mount, closed and open positions and tolerance. The
   normal controller checks still apply. The diagnostic stream lacks the
   calibration and continuous signed distances required to use these checks.
4. Only after the original, normalized and first proxy reset fail, repair
   retries alternate supports or catalog models. The resulting graph and edits
   remain separate from the benchmark. Scene IDs and reset hashes are checked
   before online fixture lookup.
5. ScriptController.Start connects an explicit command to NativeBindings on
   an equipped clone. READ requires continuous aligned visibility. Approach
   checks navigation and reach before setting a path. This library requires
   scene-specific motion clips or actuators, sensors and a callback into the
   player. The stock parser cannot use these by loading an observer alone.
6. V2 assumes integrated power on fixed computer and dishwasher models without
   plug evidence, in addition to the v1 isolated low-voltage controls. Plug
   actions invalidate the integrated-supply assumption. The metering head,
   separate coffee reservoir, empty tray and toothbrush limits are synthetic
   parameters. They do not measure asset wiring, chemical compatibility or
   a collision-free stream. A prior dose prevents reuse.

For gpu2 use the staged source under vh18/source/domiknows/embodiedAgent/unity,
with the same deps as vh12. Build from vh18 with R exported. Run worker.sh
with shard indices 0 through 11 and --v2 only in a fresh output directory.
Use the replay virtual environment from vh18 for aggregation.

    code=source/domiknows/embodiedAgent/unity
    python "$code/collect.py" .. --v2 > results18.jsonl
    python "$code/bench.py" ../virtualhome ../vh16/ids16.json --v2 > model18.json
    python "$code/motion.py" ../virtualhome/reconstructed18 ../vh14/requests14.json < results18.jsonl > motion18.jsonl

Run locally from the repository root with MODE set to standalone or joint.
Use absolute paths to the model and scripts in the validation bundle.

    python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay MODE OUTPUT.jsonl --domain eai --profile safety-integrated --vh-reconstruction model18.json --vh-commands scripts13.json

Omit both optional inputs to reproduce the unmodified baseline. The pending
field counts a rule once per plan. The operation report counts every occurrence.

The gpu2 run expanded 201 of 207 scenes. Of those, 79 completed and 122 failed,
including 82 parser errors. The six incomplete resets were 850_1, 954_2,
996_2, 509_2, 562_1 and 750_2. Two failed navigation runs ended mid-record.
Both traces were discarded. No placement or fixture clearance was inferred
from incomplete coverage or from a successful return code.
