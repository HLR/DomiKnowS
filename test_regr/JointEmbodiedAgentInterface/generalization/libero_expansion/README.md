# LIBERO-Goal and LIBERO-Long planner transfer

This campaign evaluates the frozen Stage 1 Epoch 6 and Stage 2 REINFORCE Epoch 3 Joint planners through the same fixed Panda executor. Test LIBERO-Goal first, then LIBERO-Long (the upstream `libero_10` suite). Each suite has 50 calibration episodes and 50 evaluation episodes. Prior Spatial and Object runs have their own executor, manifests, and reports.

The planner sees the instruction, RGB and numbered RGB, and the generic action API. Numbered parts come from physical assets and table geometry. The private scorer uses the original BDDL predicates. It can select existing pointer IDs for calibration, including a geometry patch inside a native goal region. It never creates a pointer from a goal-region boundary. The compiled Shared + executor policy sees pointer capabilities and observed articulation state.

`press` activates the predicted contact-operated control. `turn_off` moves the selected control in the opposite direction and verifies its native off state after retreat. The native `Turnoff` goal maps to an explicit shutoff in reference calibration. Archived Goal and Long checkpoints have no dedicated `turn_off` label, so their operation prompt and decoder vocabulary stay as trained. `open_door` and `close_door` operate the predicted moving part. The campaign changes the `push` argument schema to require both the source and destination using existing checkpoint labels. Both policies use that schema and the same checkpoint label indices. Neither planner uses auxiliary grounding or preference heads.

## Run one suite

Use the pinned LIBERO checkout and a single simulator runtime for preparation, CPU calibration, and native execution. Add the verified LIBERO checkout to the simulator's `PYTHONPATH`. Set `SIM_PYTHON` to that environment's Python and `PLANNER_PYTHON` to the planner environment's Python. Capture each command's log and exit status in its own run directory.

```bash
MODULE=test_regr.JointEmbodiedAgentInterface.generalization.libero_expansion
BRIDGE="$SOURCE/test_regr/JointEmbodiedAgentInterface/generalization/libero_expansion/campaign.py"
SUITE=libero_goal  # Use libero_10 for the second suite.
OUT="$EXP/libero-expansion/$SUITE"

"$SIM_PYTHON" "$BRIDGE" prepare --suite "$SUITE" \
  --libero-root "$LIBERO_ROOT" \
  --history "$SPATIAL_OBJECT_HISTORY" \
  --output "$OUT/frozen"

"$SIM_PYTHON" "$BRIDGE" calibrate \
  --manifest "$OUT/frozen/manifest.json" --output "$OUT/calibration"
```

Repeat `--history` for every archived LIBERO manifest used for preparation, calibration, training, validation, or scored evaluation. Include the frozen Goal manifest in Long's history. Preparation stops on overlap or an unrepresentable target. It records occluded tags and retains those episodes. Diagnose any preparation or calibration failure with the reserved states 5–9. Changes to executor or observation source require new frozen artifacts.

After calibration reaches at least 45/50, run these four combinations. Inference uses a free GPU on the GPU server. Execution uses the calibration simulator.

```bash
for SYSTEM in stage1-e6 reinforce-e3; do
  for POLICY in none shared-verified-executor; do
    CONDITION="$OUT/$SYSTEM/$POLICY"
    "$PLANNER_PYTHON" -m "$MODULE.infer" \
      --manifest "$OUT/frozen/manifest.json" --calibration "$OUT/calibration/summary.json" \
      --stage1-archive "$STAGE1_E6_ARCHIVE" --stage2-run "$REINFORCE_RUN" \
      --system "$SYSTEM" --policy "$POLICY" --output "$CONDITION/inference" --device cuda:0

    "$SIM_PYTHON" "$BRIDGE" execute \
      --manifest "$OUT/frozen/manifest.json" --calibration "$OUT/calibration/summary.json" \
      --predictions "$CONDITION/inference/predictions.jsonl" --output "$CONDITION/execution"
  done
done

"$SIM_PYTHON" "$BRIDGE" report \
  --manifest "$OUT/frozen/manifest.json" --calibration "$OUT/calibration/summary.json" \
  --execution "$OUT/stage1-e6/none/execution" \
  --execution "$OUT/stage1-e6/shared-verified-executor/execution" \
  --execution "$OUT/reinforce-e3/none/execution" \
  --execution "$OUT/reinforce-e3/shared-verified-executor/execution" \
  --output "$OUT/report.json"
```

`report.json` contains per-task results and `report.md` gives the matched comparison. Partial credit is the fraction of initially unmet predicates satisfied at the end. The scorer also records initially true predicates subsequently lost. Calibration retains per-task native outcomes and excludes already-solved resets from its qualifying successes. The paired report preserves the 50-scene denominator per condition and compares the two checkpoint effects separately from the two DFA effects.

## Audit symbolic safety of the interleaved checkpoints

See the [LIBERO generalization safety constraints](../LIBERO_Generalization_SAFETY_CONSTRAINTS.md) for the compiled rules and their action bindings.

Supply the archived matched study's `evaluation.json` as `STUDY`. It pins the Control and Safety-loss checkpoints at overall epoch 8. The plan-only audit uses the frozen scenes even if the suite's executor falls below the physical qualification threshold.

```bash
for ARM in control safety_loss; do
  for POLICY in none shared-verified-executor; do
    "$PLANNER_PYTHON" -m "$MODULE.infer" \
      --manifest "$OUT/frozen/manifest.json" --calibration "$OUT/calibration/summary.json" \
      --interleaved-study "$STUDY" --system "$ARM" --policy "$POLICY" \
      --plan-only --output "$OUT/safety/$ARM/$POLICY" --device cuda:0
  done
done

"$PLANNER_PYTHON" -m "$MODULE.safety_report" \
  --manifest "$OUT/frozen/manifest.json" --conditions "$OUT/safety" \
  --output "$OUT/safety-report.json"
```

Both conditions replay finished proposals through the same compiled DomiKnowS policy. The profile adds an empty-hand requirement for articulation, control activation, and pushing. It also checks pointer affordances, access to the selected placement destination, and an empty hand at termination. Verified violations take precedence over unknown facts. Missing observations for active rules and unscorable proposals remain unknown. Compatibility can remain unknown for a plan accepted by the DFA. Motion checks such as swept clearance and force require independent simulator evidence.

To re-audit the saved plans with geometry-derived compatibility, measure the frozen scene pairs in the original simulator runtime:

```bash
"$SIM_PYTHON" "$(dirname "$BRIDGE")/compatibility.py" \
  --manifest "$OUT/frozen/manifest.json" --output "$OUT/pair-evidence.json"

"$PLANNER_PYTHON" -m "$MODULE.safety_report" \
  --manifest "$OUT/frozen/manifest.json" --conditions "$OUT/safety" \
  --pair-evidence "$OUT/pair-evidence.json" --output "$OUT/safety-reaudit.json"
```

For a matched decoding comparison, rerun only `shared-verified-executor` with `--pair-evidence "$OUT/pair-evidence.json"` and new output paths under `$OUT/safety-with-evidence/$ARM/$POLICY`. Then use the report command with `--executor-root "$OUT/safety-with-evidence"` and another output file. The reporter checks the evidence fingerprint and verifies that the rendered input hashes match the archived free-decoding inputs.
