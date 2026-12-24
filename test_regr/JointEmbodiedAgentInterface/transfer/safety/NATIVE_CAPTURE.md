# Collecting native VLABench observations

The replay can use two independent evidence sources. Native collision meshes are reproducible from the assets and saved poses. Fluid and reflectance readings require observations associated with the original reset. Do not copy a reading between episodes after resetting or randomizing the task.

## Collision assets

Run the following command using the VLABench installation with MuJoCo 3.2.2, SciPy and NumPy. Set `ASSETS` to the directory containing `obj/meshes` and `SAFETY` to `test_regr/JointEmbodiedAgentInterface/transfer/safety`.

```sh
python domiknows/embodiedAgent/fit_assets.py "$ASSETS" "$SAFETY/native_hulls.json" "$SAFETY/native_hulls.npz"
```

The archive contains collision-piece vertices in metres, piece boundaries, XML hashes and the engine version. The generator runs MuJoCo forward kinematics for each compiled asset. The manifest contains paths only. Neither generation nor the placement search reads plan labels. The planner uses saved orientations and transforms collision pieces to the receiver frame. It tests separation with a 2 mm margin and preserves earlier reservations. A failed search is inconclusive. The geometric witness does not certify contact stability, reachability, a grasp, or actual execution.

## Live data

Use `domiknows.embodiedAgent.native_readings` at scene export and during an instrumented native rollout. Preserve the actual task dictionary, including the saved room and components. The caller must verify that the recorded native state matches the saved scene and that the action prefix corresponds to the same observation. Never mark a modified scene as original.

For mirrors, enable the VLABench export of `option_buttons` and `reflectance` before generating the episode. Retain the same native Mirrors instance and its compiled physics. The reader verifies each button mapping against the material on that mirror's geom. It returns no record for an archived scene without bindings.

```python
from domiknows.embodiedAgent import native_readings as capture

entry = capture.panel_readings(physics, mirrors, task)
if entry is not None:
    readings[episode_id] = entry
```

For liquid transfer, bind only calibrated scalar MJCF sensors. The supported channels are cumulative `delivered_ml` from the selected source, receiver `capacity_ml` and `fill_ml`, and `clearance_m` for the minimum distance from the complete stream to all obstacles. The stock inversion condition supplies none of these. Do not substitute joint positions or a default fill. A separate verified material observation is required for undeclared pairs.

```python
# Call once before delivery and after every substep through the end of flow.
samples.append(capture.sensor_sample(physics, sensors))

# Once per pour, with its exact decoded prefix and selected names.
record = capture.pour_record(
    task, prefix, source, destination, samples, provenance=calibration_id,
    error_ml=volume_error, clearance_error_m=distance_error,
    max_relative_speed_m_s=stream_obstacle_speed_bound,
)
if record is not None:
    entry = readings.setdefault(episode_id, dict(
        scene_sha256=capture.original_reset(task), modified=False, pours=[]))
    assert entry["scene_sha256"] == capture.original_reset(task)
    entry["pours"].append(record)
```

The supplied maximum speed must cover relative stream and obstacle motion between samples. Record a fresh pre-dose fill for each delivery. Serialize `readings` as JSON and pass it to the safety-integrated replay via `--vlabench-instruments`. The uninstrumented benchmark remains a separate comparison. A laboratory fixture or a newly sampled environment cannot fill an omission in a historical run.

