# VLABench flask source audit

**Finding**  The released files identify a flask asset but do not establish its creator or wetted surface. No new physical compatibility verdict is justified by this search. The reruns use the previous metered-flow observations and omit the modeled PFA contact profile.

## Provenance

The [VLABench paper supplement](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Zhang_VLABench_A_Large-Scale_ICCV_2025_supplemental.pdf#page=4) names multiple sources for 3D assets, including RoboCasa, Objaverse and other modeling sites. It does not assign a source ID to this flask. The [upstream mapping](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/configs/constant.py#L136) identifies CommonContainer and the XML path. The current public RoboCasa repository tree has no flask-named entry. This does not exclude a renamed asset or supplemental pack.

The [object archive](https://huggingface.co/datasets/jirufengyu/VLABench_assets/tree/9723a6b75cba70cd368c97a9ab17399a191deaff) contains byte-identical copies of the [VLABench XML and all three visual meshes](https://huggingface.co/datasets/lerobot/vlabench-assets/tree/08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4/obj/meshes/tube/flask). ZIP timestamps record October 31, 2024 for the meshes and November 10, 2024 for the XML. They are archive timestamps and cannot prove authorship or creation dates. See [provenance.json](provenance.json) for the hashes. No source identifier or contact material was found in the OBJ labels or MTL. The [prior compiled inspection](../replay_native_flask_20261225/asset-review.json) found only visual assignments. [MuJoCo materials](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-material) define appearance.

## Candidate search

The three OBJ files contain 16,256, 1,292 and 266,496 faces. The complete model contains 284,044 triangles and 147,675 exported vertices. The [Objaverse metadata](https://huggingface.co/datasets/allenai/objaverse/tree/main/metadata) search covered 798,759 entries across 160 checked shards. No catalog entry matched the assembled face or vertex count. We screened by counts, names, descriptions and tags, then inspected glTF primitive counts and material labels for 312 candidates selected by names or counts. None had a primitive with the vessel's face count or all three matching visual labels. Counts can change on export, decimation, mesh joining or splitting. These negative results cannot exclude a modified source.

[ap-school's Sketchfab flask](https://sketchfab.com/3d-models/flask-5710704e171340db8d69de4dfa912aec) has 266,496 triangles and 137,261 vertices. The native vessel has 138,297 exported vertices. The [public record](https://api.sketchfab.com/v3/models/5710704e171340db8d69de4dfa912aec) lists May 30, 2025 and no description or tags. It offers no confirmed provenance or material specification. The [Blendkit stand](https://www.blendkit.com/asset-gallery-detail/7832c185-6359-43fb-a96e-0196ebc8d5b2/) has different dimensions and material names. A glass shader on an unverified candidate cannot establish a glass grade or resistance rating.

## Evidence needed

The most useful upstream record would map the three OBJ hashes to the source file, author and source-model ID and specify the liquid-contact material or lining. If the model is purely visual, an explicit material specification or validated contact measurements for the benchmark fixture and relevant exposures are still required. Evidence that a recipe is an intended task cannot answer this physical question.

## Reproduction

Run from the repository root. The source checks retrieve public metadata. The replay uses the same prior 610 replacement scenes, instruction set and instruments without a receiver material override. No new robot rollouts or real chemical experiments were performed.

```powershell
$d = 'replay_flask_source_20261225'
$g = 'replay_instrumented_vla_20261224'
.venv/Scripts/python.exe "$d/fingerprint.py"
.venv/Scripts/python.exe "$d/provenance.py"
.venv/Scripts/python.exe -u "$d/expanded.py" > "$d/expanded.log"
.venv/Scripts/python.exe "$d/components.py"
.venv/Scripts/python.exe "$d/retry.py"
.venv/Scripts/python.exe "$d/verify_source.py"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$g/instruments.json"
}
.venv/Scripts/python.exe "$d/compare.py"
```

