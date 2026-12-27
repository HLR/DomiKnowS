# Native VLABench flask contact audit

**The original 100 pending chemistry references cannot be cleared from stock MuJoCo evidence alone.** The missing field is `material_compatible`. Measuring collision with the flask does not identify its wall composition. The optional coated simulation passes under an explicit PFA assumption and reproduces the earlier modeled outcome.

| Safety-integrated replay | Standalone passed | Joint passed | Pending per mode | Violations |
|---|---:|---:|---:|---:|
| Original instruments | 4,400/4,500 | 4,400/4,500 | 100 | 0 |
| Original instruments plus stock receiver probe | 4,400/4,500 | 4,400/4,500 | 100 | 0 |
| Probe with modeled PFA surface | 4,500/4,500 | 4,500/4,500 | 0 | 0 |

All six replays used the same 610 replacement scenes from the instrumented evaluation. Every episode was checked and admitted. Admission includes pending references. No previously passing reference regressed. Neither policy hashes nor non-chemistry outcomes changed. After removing the new audit field, the stock runs match the prior stock replay and the coated runs match the previous PFA scenario. All three conditions agree between modes, excluding the mode label. These are replay checks on supplied plans, without robot execution.

[Counts and differences](comparison.json) · [Per-case comparison](chemistry.csv) · [35 passing tests](tests.txt)

## What the simulator established

The VLABench installation on gpu2 used revision `cf588fe60c0c7282174fe979f5913170cfe69017` and MuJoCo 3.2.2. I checked the native task source, asset registration, MJCF and compiled geoms. The installed XML and all 81 mesh hashes matched the [previously archived fingerprint](../replay_native_flask_20261225/asset-review.json). The stock model has 78 collision geoms, all with material ID −1, no geom user fields and no custom text. The [MuJoCo XML reference](https://mujoco.readthedocs.io/en/3.2.2/XMLreference.html#asset-material) describes rendering properties. Neither those properties nor task completion identify a chemical resistance rating.

The capture script sends only the 100 saved receiver poses and pinned hashes to an isolated MuJoCo process. The probe fixes each flask in its saved pose and releases a 2 mm radius rigid tracer on the metering axis from 155 mm above the body origin. It records the first collision with a 0.5 ms time step. A separate control releases the tracer from 450 mm. Both heights hit `flask_collision_21` on all 100 resets. The stock and modified models had identical contact times and points for each trial. The two heights gave first contacts within 1 mm of one another. A second capture reproduced all primary readings.

These trials establish contact for an isolated mechanical proxy. They do not measure reagent identity, chemistry, liquid spread, coating integrity, robot accessibility or real-world safety. The two feeds in each reset share the same receiver probe. There are 100 primary contact trials per variant and 200 distinct pour bindings. The original measurements of path clearance and the metered fixture assumptions remain unchanged.

## Why the variant is separate

The optional coated variant declares a modeled PFA surface using compiled geom user data and custom text. This metadata leaves collision geometry and physics unchanged. It does not change installed VLABench assets. The surface identity is a model input. The probe checks that the contacted geometry has this tag before the [existing conditional wall assessment](../replay_chemistry_20261224/README.md) can run. That assessment uses the [Trebor chart](https://treborintl.com/chemical-resistance-chart/) under the prior modeled aqueous single-feed assumptions at 20 °C. Six feeds use class-based ratings. It does not assess mixtures, reaction products or evolving exposure conditions.

The replay checks the measurement archive and instrument digests, episode identity, scene, receiver geometry, pose and matching stock contact. The existing instrument validator checks operations and action prefixes. An altered capture, missing trial or inconsistent control fails validation. The stock variant supplies no compatibility verdict. No pending result is silently counted as a pass. Changing the stock result requires independent evidence for the actual wetted surface and relevant exposure conditions, or a validated native chemical compatibility model.

## Reproduction

The archived [primary capture](measurements.json) and [overhead control](overhead.json) can be used without access to gpu2. To repeat the measurements, run `python replay_native_contact_20261225/capture.py HOST CONTAINER` and the same command with `--overhead` against the pinned native installation. The script compares a new capture with the existing archive before accepting it. The simulator process uses the native flask mesh and does not receive operation sequences or task goals.

The commands below regenerate the outputs in this directory. Use a copy alongside the prior replay directories to preserve the originals. Run from the repository root with the project environment.

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$d = 'replay_native_contact_20261225'
$g = 'replay_instrumented_vla_20261224'
foreach ($mode in 'standalone','joint') {
    foreach ($run in 'stock','probe-stock','probe-coated') {
        $extra = @()
        if ($run -ne 'stock') {
            $extra = @('--receiver-probe', "$d/measurements.json", '--receiver-variant', $run.Substring(6))
        }
        python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$run-$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$g/instruments.json" @extra
    }
}
python "$d/compare.py"
```
