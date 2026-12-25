# Stock flask specification audit

Standalone and joint safety-integrated replay each admitted all 4,500 VLABench references. In both modes 4,400 passed, 100 remained pending solely on `material_compatible`, and zero had violations. All 200 pour assessments remain unknown. No original field changed in either mode and no episode differed between modes.

## What the release establishes

The upstream [mapping](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/VLABench/configs/constant.py#L131) names a CommonContainer. Its [downloader](https://github.com/OpenMOSS/VLABench/blob/cf588fe60c0c7282174fe979f5913170cfe69017/scripts/download_assets.py#L7) links to the [official object archive](https://drive.google.com/file/d/1ldEMZua2OzXHJTYTCP0IGVU1aFYBCMu-/view). Drive metadata and the [pinned mirror](https://huggingface.co/datasets/jirufengyu/VLABench_assets/tree/9723a6b75cba70cd368c97a9ab17399a191deaff) agree on the 4,987,960,728-byte size and SHA-256 digest. The archive identity is based on both providers' checksums. The inspection fetched selected ZIP ranges and independently hashed all 83 flask files. The XML, 81 meshes and MTL file match the archived native and source reviews.

[Release evidence](release.json) includes the complete flask inventory. No other archive path contained “flask”. A bilingual keyword scan of all 12 experiment JSON and text files found no material, lining, concentration, temperature or duration terms from the [search list](archive.py). [Branch and issue results](upstream.json) cover the four public branches' path names and public GitHub issues and pull requests mentioning flask, borosilicate or wetted. These are bounded searches. They cannot rule out unpublished information.

The [visual materials](https://mujoco.readthedocs.io/en/3.2.2/XMLreference.html#asset-material) and [previous native contact measurements](../replay_reagent_contact_20261225/README.md) cannot identify an interior grade. There is no basis to assign a commercial glass specification or a coating to this generic model. A local maintainer request asks for a version-specific attribution or confirmation that this property is undefined. No issue or email was sent.

## Using a declaration

[The verifier](../test_regr/JointEmbodiedAgentInterface/transfer/safety/stock_flask.py) preserves direct reviewed observations and adds a specification-based route. Neither the simulator nor replay inputs can approve a source.

1. Obtain a declaration identifying this exact release, asset and contacted interior. Check the issuer and confirm the source really covers the asset, grade and lining. If the maintainers leave the wall unspecified, keep stock compatibility unknown. A hypothetical vessel belongs in a separate profile.
2. Keep the approved source bytes and a JSON declaration beside the verifier as `spec-<digest>.source` and `spec-<digest>.json`. Use the canonical `component_key` of the declaration for the digest and pin it in `SPECIFICATION` after review. Required keys are `archive_sha256`, `stock` (XML and mesh digests from the [exposure manifest](../replay_stock_wall_20261225/requests.json)), `asset` (the mapped XML path), `surface` (exactly `wetted interior`), `issuer`, `source`, `locator`, `grade`, `lining` and `source_sha256` (SHA-256 of the original source bytes).
3. Review the actual mixture and conditions for each covered exposure. Use the [prior assessment format](../replay_stock_wall_20261225/README.md) with `basis` set to `specification`, `specification` set to the declaration digest and documented `initial_contents`, `concentrations`, `temperature` and `duration` strings. Only group exposures covered by the same review. Include prior doses and the initial 20 mL of unspecified contents. Leave unsupported exposures out. Pin the reviewed report in `APPROVED`. Hash verification checks integrity and binding. A human reviewer must validate the scientific evidence.

No declaration or report was pinned. The 59 focused tests include synthetic evidence for both outcomes, wrong assets, wrong release, exterior-only attribution, missing conditions and altered source bytes.

## Reproduction

Run in PowerShell from the repository root. The optional online audits update the release and search snapshots. Recheck Drive metadata separately when changing releases. Replays use the same 610 replacements and recorded instruments as the [stock wall baseline](../replay_stock_wall_20261225/README.md). No new simulator runs are required to compare these recorded references.

```powershell
$d = 'replay_stock_spec_20261225'
.venv/Scripts/python.exe "$d/archive.py"
.venv/Scripts/python.exe "$d/upstream.py"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root replay_instrumented_vla_20261224/replacements --vlabench-instruments replay_chemical_interaction_20261225/instruments.json
}
.venv/Scripts/python.exe -m "$d.compare"
```

[Comparison](comparison.json) checks each mode against the prior stock replay, treating the formerly absent declaration field as null. It checks all original fields and reconstructs the 200 exposure IDs against the native controls.
