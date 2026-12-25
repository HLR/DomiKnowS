# BEHAVIOR reference corrections

The default dataset preserves the previous replay. Pass `repaired_references=True`
to `load_eai_dataset` or `--eai-repaired-references` to the framework replay
CLI to select `behavior-repaired-v1`. Record the variant when reporting scores.
This changes replay inputs. It does not measure learned planning improvements.
New object labels follow the original vocabulary, and the action and object
pairs available in the examples reflect the edited trajectories.

## What changes

* Eight plans now establish the required placements. The meal pairs each
  salad with a distinct plate, and the stocking plan avoids moving candy a
  second time. The other six plans address the vacuum, carrots, packed bag,
  dates, floorboards and paired groceries.
* The high chair stays in place during cleaning. The tea plan places the
  lemon on a kitchen table before slicing and delays heating. These changes
  remove specific violations. Missing observations still count as pending.
* Two translated goals had additional conditions absent from the
  [upstream BEHAVIOR targets](https://raw.githubusercontent.com/embodied-agent-interface/embodied-agent-interface/531c62f8df2cb392bdf1907923c76da41cad4fe6/src/behavior_eval/evaluation/action_sequencing/resources/prompts/helm_prompts.json).
  Furniture requires two lamps and one chaise beside their specified landmarks.
  School supplies require the folder and book each beside the backpack, four
  items inside it and the backpack on the bed. The variant omits the extra
  chaise–bed contact and folder–book adjacency. The original goals still fail.
* Two iGibson initial observations supplement the public scenes. For each
  exact demo, reset BEHAVIOR EvalEnv and query the table's OnFloor state
  against the specified room floor before taking any action. The coffee table
  is already in scope for the shoes. The tea task uses a kitchen table that
  exists in the scene outside the original task object list. These readings
  do not measure post-action outcomes or certify physical execution.

## File format

`reference_repairs.json` indexes changes by demo ID. Each operation key is
a zero-based index in the original plan. Its list replaces that step, an empty
list deletes it, and the index equal to the original length appends steps.
The loader checks the goal and action token digest and the scene digest
before applying changes. `support_resets.json` binds observations to those
same scenes. Explicit runtime snapshots take precedence over supplements.

To reproduce, run the following command for each combination of
`standalone` or `joint` and `benchmark-compatible` or `safety-integrated`,
using a distinct output file for each. Omit the final flag for the baseline.

```text
python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay standalone replay.jsonl --domain eai --profile safety-integrated --eai-repaired-references
```
