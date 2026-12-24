# VLABench placement evidence

For safety-integrated planning, `benchmark.py` matches component names, classes, asset paths and reset poses to `placement_catalog.json`. The loader also indexes the enclosing room. Only its explicit scene label may be absent from the component inventory. Geometry-changing overrides, missing bodies and invalid poses disable the placement search.

`domiknows/embodiedAgent/placement.py` searches the selected receiver's local frame with a 2 mm margin. It checks the named billiard pocket, open gift box walls, vase opening and stem section, or available support area. After a 9 by 9 grid search it also tries obstacle boundaries. Cards lie flat, tubes stay upright and hammers can rest on their side. For plates and open toy boxes tilted more than about 5.7 degrees, the gravity line through the oriented envelope center must intersect its base with clearance. Other receivers require a near-vertical axis. Inverted receivers cannot qualify.

The catalog stores rotated toy projections, individual flower collision bounds and a second insertion axis for broad stems. The vase solver maximizes a circle inside separating planes for the convex wall pieces, then checks the radius against the original geometry. A stem must clear the top 52 mm for a 50 mm insertion. If nearby obstacles intersect the whole flower envelope, the planner tests individual parts at 24 angles about the stem.

Projected placements reserve space for later operations in the same prefix. A hammer push on the modeled sliding nail uses the full joint travel as an obstacle. Unmodeled motion or an unresolved placement invalidates further projections.

The planning audit records the footprint center and half-extents in metres as `fit_witness`. Material compatibility is checked separately. A failed search leaves `pair_fit` unknown. Pours need stream clearance and receiver capacity. Physical execution still needs its own measurements of the selected pose, occupancy and motion.

## Planning measurements

The safety-integrated replay accepts `--vlabench-instruments FILE`. Supply a JSON object keyed by episode ID. Each entry must carry `modified: false` and the matching `scene_sha256` computed by `component_key({"components": components, "room": scene.get("scene")})` from the saved task. The hash checks identity only. Use independently verified readings from the original scene.

* For a mirror panel, `reflectance` maps each button name to its measured fraction in [0, 1]. The native touch test qualifies operability independently. A missing or ambiguous rank stays unknown.
* For liquid transfer, `pours` contains records with zero-based `operation`, `prefix_sha256` from `digest(plan[:operation])`, `action` equal to `pour`, exact `subject` and `destination`, and a nonempty instrument `source`. Record `dose_ml`, `capacity_ml` and `fill_before_ml` as lower and upper bounds. The measured fill must include earlier deliveries. Each stream certificate needs `stream_path.samples_m` and `stream_path.maximum_travel_m` covering all obstacles and intervening motion. Supply a verified `material_compatible` Boolean for undeclared pairs. Each new pour needs its own reading.

The default replay uses only available observations. The stock inversion test supplies no volume measurement. A touch response supplies no mirror rank. These planning observations cannot authorize physical dispatch.

## Reproducing the catalog

Run from the repository root with MuJoCo 3.2.2, NumPy and SciPy. Compare the output with the existing catalog before replacing it.

```sh
python domiknows/embodiedAgent/fit_assets.py /path/to/VLABench/assets test_regr/JointEmbodiedAgentInterface/transfer/safety/placement_catalog.json > candidate.json
```

The generator takes asset paths and class names from the existing inventory and recomputes collision bounds and XML digests. It does not read reference plans or evaluator outcomes.

