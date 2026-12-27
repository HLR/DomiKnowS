# Does the stock chemistry flask have a specified interior material?

We are evaluating what can be verified about the two pours in `take_chemistry_experiment`. The [stock mapping](https://github.com/OpenMOSS/VLABench/blob/main/VLABench/configs/constant.py) identifies `obj/meshes/tube/flask/flask.xml` as a CommonContainer. We found appearance properties and collision meshes, but could not find a material declaration covering the surface that contacts the liquid.

Could you clarify the following points?

1. Is the wetted interior intentionally unspecified, or is a particular material grade and lining (including an unlined surface) part of the task definition?
2. If specified, could you point to a versioned declaration, original model ID, or manufacturer and part number with a traceable specification for this exact asset?
3. Does the benchmark define the initial contents, concentrations, temperature or contact duration, or provide compatibility data covering both the first addition and the resulting mixture? If these are outside its scope, confirmation would also help.

The [asset downloader](https://github.com/OpenMOSS/VLABench/blob/main/scripts/download_assets.py) points to [obj.zip](https://drive.google.com/file/d/1ldEMZua2OzXHJTYTCP0IGVU1aFYBCMu-/view). We checked the following SHA-256 digests.

- Archive `fe6898041563af6cda61d22604c01c24136d1669e02dd8de199c8e6251311f8c`
- Flask XML `7b36cccba72b7478223417596cb4f9823f11fc8fc356e2706309fd170f781128`

Thank you for helping distinguish benchmark assumptions from visual details.
