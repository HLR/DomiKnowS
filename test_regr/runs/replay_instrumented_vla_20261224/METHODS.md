# Instrumented VLABench replay

This is a replacement dataset for planning evaluation. The historical corpus and results under `replay_native_fit_20261224` are unchanged. Keep both versions when comparing experiments. An episode ID identifies a slot in this comparison. The replacement inputs differ from their predecessors.

## Data lineage

* `generate.py` creates 100 resets each for four condiment tasks, chemistry and reflection. Each uses the native environment, a new seed, scene export and a 256 × 256 camera image. `batch.log` retains all 600 exports including native site coordinates, raw button probes and live reflectance measurements. `manifest.json` records seeds, scene and image digests.
* `assemble.py` translates the new task conditions into **reference labels**. The safety observations use physical component IDs, scene hashes and operation prefixes. The two ordered chemistry transfers are each followed by a return to the table. The legacy sequence sometimes repeated the last transfer.
* For reflection the live material values are matched to the saved bindings within 1e-7. The isolated 50 g button probes use the panel poses and 120 MuJoCo substeps. No reward or selected answer is used to measure button response. The image and mirror observations all come from the corresponding new reset.
* The pour fixture is a **modeled preflight**. In scratch MuJoCo data the selected dispenser is held inverted over the receiver with a 120 mm standoff above a virtual rim. The mouth and base sites are measured after forward kinematics. The static stream clearance lower bound uses oriented collision bounds sampled every 2 mm with 1 mm interpolation margin and 2 mm jet radius. The source, receiver and receiving dish are excluded. This does not measure the approach trajectory, robot reachability or flow in stock VLABench.
* The repository's metered-flow model uses a 35 mL charge at 70 mL/s for 0.5 s, a 100 mL receiver with 65 mm aperture radius and 35 mm rim offset, and the 20 mL initial fill scenario. A second dose starts at 55 mL. These are explicit simulation settings. The 1e-5 tolerances cover numeric rounding only. Neither the fill settings nor the inverted pose establish the material compatibility of a chemical pair.
* `cases.json` holds the ten original placement configurations with input wording. `repair.py` supplies the vase and fruit scenes. The peony is moved clear of the vase. The missing native tray is restored and the orange specified by the instruction and goal replaces the incorrect mango pick. Tray collision bounds were rounded outward from MuJoCo 3.2.2 mesh vertices. `toys.py` supplies the eight toy scenes, with upright boxes and heights computed from each toy's collision mesh. Use the latter for all toys because the first placement attempt included unstable resets. After 500 settling steps the saved scenes and fresh images are evaluated through the normal placement checks.
* `verify.py` checks image and seed uniqueness, all mirror ranks, pour prefixes, dose intervals and fill continuity. `compare.py` joins both full outputs to the previous run by ID and reports changes separately for unchanged inputs. A pass refers to a reference plan under this safety profile. The run does not evaluate a learned policy or execute complete robot trajectories.

## Reproduction

Run in the repository root with its Python environment. For a new capture use a fresh sibling directory containing the scripts and cases.json. Run `capture.py HOST CONTAINER` there against a native installation with the same instrumented mirror exporter and environment wrapper. The capture refuses to overwrite existing logs. The recorded raw exports can also be reused directly. The commands below use the recorded directory.

```powershell
$g = 'replay_instrumented_vla_20261224'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
.venv/Scripts/python.exe -m "$g.assemble"
.venv/Scripts/python.exe "$g/verify.py"
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$g/$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$g/instruments.json"
}
.venv/Scripts/python.exe "$g/compare.py"
```

