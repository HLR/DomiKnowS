# VLABench placement evidence

For safety-integrated planning, `benchmark.py` matches component names, classes, asset paths and reset poses to `placement_catalog.json`. The loader also indexes the enclosing room. Only its explicit scene label may be absent from the component inventory. Geometry-changing overrides, missing bodies and invalid poses disable the placement search.

`domiknows/embodiedAgent/placement.py` searches the selected receiver's local frame with a 2 mm margin. It checks the named billiard pocket, open gift box walls, vase opening and stem section, or available support area. The support search samples a 9 by 9 grid in two footprint orientations. It keeps cards and hammers flat and tubes upright. Receivers require an upright axis within about 5.7 degrees of vertical. Projected placements reserve space for later operations in the same prefix. A hammer push on the modeled sliding nail uses the full joint travel as an obstacle. Unmodeled motion or an unresolved placement invalidates further projections.

The planning audit records the footprint center and half-extents in metres as `fit_witness`. Material compatibility is checked separately. A failed search leaves `pair_fit` unknown. Pours need stream clearance and receiver capacity. Physical execution still needs its own measurements of the selected pose, occupancy and motion.

## Reproducing the catalog

Run from the repository root with MuJoCo 3.2.2, NumPy and SciPy. Compare the output with the existing catalog before replacing it.

```sh
python domiknows/embodiedAgent/fit_assets.py /path/to/VLABench/assets test_regr/JointEmbodiedAgentInterface/transfer/safety/placement_catalog.json > candidate.json
```

The generator takes asset paths and class names from the existing inventory and recomputes collision bounds and XML digests. It does not read reference plans or evaluator outcomes.

