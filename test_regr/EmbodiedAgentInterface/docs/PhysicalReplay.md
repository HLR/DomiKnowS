# EAI physical replay

## BEHAVIOR

Use the EAI fork at revision `531c62f` with its iGibson simulator. Apply
`utils/behavior-physical.patch` once from the root of a clean external EAI
checkout with `git apply /absolute/path/to/behavior-physical.patch`. Verify
with `git apply --reverse --check /absolute/path/to/behavior-physical.patch`.
This includes the earlier pour patch. Use a clean checkout when upgrading.
Both pour operations now snapshot the source children before reparenting.
The installed gpu2 checkout already has this change.

The patched evaluator invalidates the cached Open state after joint changes,
stores the measured state, and rechecks access after navigation before placing
or pouring into a receiver. It also supplies the missing flap annotation for
the iGibson 2.0.6 backpack model `articulated_bag_000` (joint `j_0_1`).

### Planning observations

Before any action, capture `igibson_snapshot(env.obj_name_to_obj,
env.action_env.robot_inventory)` from `domiknows.embodiedAgent.simulator`.
The shared EAI adapter binds only measured joint counts and Boolean aperture
states from `JointEmbodiedAgentInterface/transfer/safety/igibson_resets.json`.
The reset digest is SHA-256 of the corresponding parsed `scenes/initial.jsonl`
scene serialized with sorted keys and compact JSON separators. A different
reset, continuation, supplied graph or live snapshot bypasses this lookup.
The audit tracks later opening and closing through the planner's effects.
Post-action results and reference tokens are excluded from the catalog.
These observations support planning only. Dispatch requires current evidence.

### Assisted grasp and physical measurements

The safety-integrated profile also uses `igibson_grasps.json` in the same
directory as the aperture catalog. To regenerate it, call
`assisted_grasps(env.simulator, env.obj_name_to_obj)` at reset, store the
result under `instances` with the demo ID in `key`, and pass the samples
and canonical scene mapping to `grasp_catalog` in
`domiknows.embodiedAgent.instruments`. Store the returned mapping under
`resets`. A live snapshot can instead supply `assisted_grasp`. The provider
requires exact body membership, including slices owned by a multiplexer.
Category eligibility answers whether assisted grasping is available. Grip
stability, reachability and motion clearance remain separate. The scripted
BEHAVIOR evaluator can move an object even when assisted grasp is disabled.

For either EAI planner, pass `physical_instruments=bundle` to the framework
episode or replay call with default safety evidence. The bundle contains
`modified=False`, the `eai_scene_hash` of the safety audit context in
`scene_sha256`, and a list of `observations`. Each observation binds the
zero-based operation, event prefix digest, pre-operation state digest,
action, subject, destination, rule and source, using the existing SceneEvidence
format. Put instrument data under `measurements.physical`. Supply measurements
from an independent trusted instrument, never from a generated plan.

* Electrical readings use voltage and moisture intervals plus device-specific
  ratings, cord requirement and connection status. Plug state alone is insufficient.
* Transfers require pair identity, oriented extents, occupancy-adjusted
  free dimensions, support after settling and material compatibility.
  Insertions additionally require the opening dimensions and containment
  evidence. Post-release closest-point distances are diagnostic only.
* Fixture traces use `kind="necessary_sweep"`, engine `unity` or `igibson`,
  all forbidden-collider distances, relative motion bounds between samples,
  and a clearance threshold in metres. Only actual controller traces with
  reviewed contacts from original scenes qualify. `fixture_probe` supports
  multi-joint PyBullet diagnostics and restores state even on error.
* The remaining instruments compare required and observed aperture gaps,
  account for prior liquid doses, check tool and workpiece conditions along
  a measured blade path, and compare exposure and material temperatures in
  kelvin alongside heating-zone clearance.

The input examples and rejection cases are in
`transfer/safety/test_instruments.py` under the joint benchmark.

`load_eai_dataset` restores the human NEXTTO annotation and the quantified
adjacency goal from BDDL `sorting_mail/problem0.bddl` for the known stale
mail example. The cached source data remains unchanged. Regenerate derived
reference labels after updating. Report each action return separately from
the final task goal. The evaluator can teleport objects during its final step.

## VirtualHome

Use the v1 Unity client with EAI TrimmedTestScene1 initial graphs and scripts.
The simulator must have a writable output directory under /tmp.

```python
from test_regr.EmbodiedAgentInterface.utils.virtualhome_replay import replay

result = replay(client, task_id, initial_graph, original_script, allow_modified=True)
```

By default only the original scene is attempted. With explicit opt-in,
the adapter retries without unavailable background assets, then without
unreferenced distractors in the 2000+ ID range. Seven scene-specific support
hypotheses are attempted last. Each attempt starts with a reset and retains
collision checks. Compare object IDs, normalized names, states and relations
before execution. A graph match cannot establish identical geometry.

The replay snapshot records available plug states and fixture bounds.
For controller collision traces, `unity_sweep` calls the optional
`client.fixture_trace(target, action)` extension. The stock Linux v1 client
does not expose it. Missing traces and modified scenes cannot certify a sweep.

Use the attempts list to inspect removed IDs and assumed ON edges. Never
transfer measurements from a modified scene to the original safety profile.
Missing required assets need matching prefabs and interaction metadata.
Unsupported verbs need a simulator with corresponding action semantics.
Do not silently substitute different objects or omit script instructions.

## Controller preflight and replay diagnostics

Both EAI adapters accept a physical_instruments resource with the verified
scene_sha256, modified=False, and an optional preflight(request) callback.
The callback runs for necessary_sweep_clear and transfer_compatible. It must
resolve the exact entity instances and reproduce the scene, prefix, operation
and pre-operation state in a disposable simulator. Return None if that is
impossible. The same records can be supplied as state-bound observations
under measurements.physical. A controller record must match the engine and
scene as well as the operation. Do not mix recorded and live readings for the
same operation.

Use domiknows.embodiedAgent.controller.motor_preflight for the selected
single-axis Bullet motor and placement_preflight for a rigid object. Supply
a calibrated upper bound on relative point speed including obstacle and
angular motion. The placement callback must apply commands without advancing
the clock or changing poses directly. It also supplies actual grasp and
relation queries and the measured pair geometry, aperture and materials.
Run on a disposable clone. Bullet saveState does not roll back motor
commands, removed constraints, Python caches or controller state.

For a custom controller, supply the selected controller name, preflight phase,
modified=False, selected=True, all_colliders=True, contacts_reviewed=True,
completed, required_m, dt, ticks and consecutive frames numbered 0 through
ticks. Each frame includes gap_m to the nearest forbidden collider and
travel_m bounding relative travel since the previous tick. An articulation
includes the part and its measured position at each tick. A placement includes
release_tick, relation_verified and per-frame held, contacts, speed_m_s and
speed_rad_s. Contact records identify the object, gap_m and normal_z.
An allowed support has an upward normal of at least 0.95 and penetration
no deeper than 1 mm. Stable support requires 100 ms below 1 cm/s and
0.05 rad/s. These are simulator tolerances. An uncertified interval remains
unknown even when no contact was sampled.

The BEHAVIOR replay_step hook runs a separate motor trial against the
benchmark setter endpoint. It excludes direct hinge mounts for diagnostics.
It also samples the released object's surroundings for half a second or
until contact. Use contacts_only=True for unstable compound-mesh distance
queries, including the second lettuce in preparing_salad. Manifold-only
sampling cannot certify clearance. These trials cannot establish a safe
approach or the original controller path. The default benchmark supplies
neither this calibrated preflight nor Unity collider telemetry.

To run the independent clear and obstructed Bullet cases in a PyBullet
environment, import controller_smoke from the joint transfer safety package
and call controller_smoke.run(pybullet, domiknows.embodiedAgent.controller).
