# Which native observations can be recovered?

The original assets and saved poses support a geometric check. The original liquid state and shuffled mirror ratios cannot be established from the available snapshots. The diagnostic probes below were run in the native VLABench environment. No counterfactual data entered the 4,500-reference safety replays.

## Condiment and chemistry transfers

The [input audit](../replay_pending_20261224/inputs.log) found an instruction and two images per episode. The [operation inventory](../replay_pending_20261224/measurement-gaps.csv) has 400 condiment pours and 300 reagent pours in 100 chemistry plans. I matched every source to its native XML. The 700 pours use 17 distinct XML paths, all covered by the 19 tested dispenser variants.

The [probe](native_identifiability.py) constructed each native entity, compiled a MuJoCo model with a free joint, set an upright pose, then inverted the same object. It evaluated the native `PourCondition` in both poses and inspected sensor counts and exported fields. All [19 models](flow.log) gave false upright and true inverted, with zero native dispenser sensors. The task condition checks the relative heights of two sites. A successful inversion does not measure a dose or stream.

Neither a receiver mesh nor an assumed cartridge size supplies the original pre-dose fill. The separate metered example in the repository uses hypothetical fills that can produce opposite safety outcomes for the same action. Collect calibrated fill, capacity, delivered volume and stream clearance at the exact action prefix. The 100 chemical plans also need independent material compatibility evidence.

## Reflection questions

All 100 archived mirror components omit both `reflectance` and `option_buttons`. Native construction from the saved fields raises a missing-argument error. Re-running the randomized generator produces a new permutation. The archived runs examined on the native host contain predictions and scores with no corresponding material or volume traces.

The [controlled rendering experiment](swap.log) used one native Mirrors asset, identical lighting, geometry and camera, and all six permutations of three ratios. Changing the first ratio changed the image. Holding it fixed and exchanging the other two produced identical pixel hashes in each of the three pairs. This shows why ranking three mirrors from a single visible reflection can be ambiguous. It does not establish a rank for an archived panel.

I tested [live material capture](control_capture.log) on a fresh, explicitly bound fixture. It read all three correct values and returned no result when the binding was removed. Use the [capture instructions](../test_regr/JointEmbodiedAgentInterface/transfer/safety/NATIVE_CAPTURE.md) to preserve those readings at export. Original model files with their matching per-button assignments or an original validated observation archive could still supply the missing evidence.

## Passive motion of tilted boxes

The [passive diagnostic](settle.py) attached the native table and free component bodies at their saved poses. It ran 1,000 one-millisecond physics steps with zero initial velocities and no controller. See [measurements](settle.log). This isolates sensitivity to the starting pose. The original velocities and controller contacts are unknown, so a box that rights itself in this diagnostic cannot be substituted for an original receiver. Measurements from this diagnostic appear in separate columns of the [placement review](placement-review.csv).

