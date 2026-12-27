# Native VLABench flask investigation

## Finding

The native asset does not specify the wetted wall material. No grade of glass, metal or polymer can be verified from these files. All 100 chemistry episodes use this same asset. The simulator's acceptance of an ordered experiment does not provide a chemical compatibility rating.

## Evidence

* The [LeRobot asset](https://huggingface.co/datasets/lerobot/vlabench-assets/blob/08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4/obj/meshes/tube/flask/flask.xml) and a [second copy](https://huggingface.co/datasets/jadechoghari/vlabench-asset/blob/de659957f92d843fe539c82ae90d0086a6e9bc3a/assets/obj/meshes/tube/flask/flask.xml) both match the local placement catalog's XML SHA-256 `7b36cccba72b7478223417596cb4f9823f11fc8fc356e2706309fd170f781128`. The mirrors establish file identity against the catalog. They provide no independent statement about composition. The simulator host was unavailable by SSH, so I compiled the matching public asset locally.
* The complete 81-mesh model compiled with MuJoCo 3.2.2. Its three visual geoms use Black.001, Chrom.001 and Material.002. The separate MTL contains optical parameters only. All 78 collision geoms have material ID -1. The [MuJoCo material definition](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-material) concerns appearance. Even a named appearance would not establish chemical resistance.
* At upstream revision `cf588fe60c0c7282174fe979f5913170cfe69017` the [asset mapping](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/configs/constant.py#L136) assigns CommonContainer. The [chemistry task](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/tasks/hierarchical_tasks/composite/take_chemistry_experiment.py) uses the [experiment definitions](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/configs/task_related/experiment.json) and the configured flask. These establish intended task use. They supply no reagent-to-wall ratings.
* The 100 instructions and ordered solution pairs matched the upstream experiment definitions. All 200 operation prefixes, tube solutions, destinations and reset digests matched the archive. No PFA metadata or material verdict was supplied. The prior metered-flow volume and clearance model was retained for comparability. These are planning replays, without new robot rollouts.
* Resolving the missing predicate requires verified information for this exact asset, such as a maintainer's explicit wall specification and applicable exposure conditions with corresponding ratings, or a validated contact assessment for each relevant feed. The missing field is not evidence of incompatibility.

## Reproduction

Run in PowerShell from the repository root. Asset inspection and experiment verification read pinned upstream files. The replay uses the existing capture and local reference corpus.

```powershell
$d = 'replay_native_flask_20261225'
$g = 'replay_instrumented_vla_20261224'
uv run --no-project --python .venv/Scripts/python.exe --with mujoco==3.2.2 python "$d/inspect_native.py"
.venv/Scripts/python.exe "$d/verify.py"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/original-$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$g/instruments.json"
}
.venv/Scripts/python.exe "$d/compare.py"
```

