# Joint EAI and VLABench quick start

See the [full Joint workflow guide](README.md) for architecture, training options, and checkpoint compatibility.

## Table of contents

- [1. Set up the paths](#1-set-up-the-paths)
- [2. Train a new snapshot](#2-train-a-new-snapshot)
  - [Fresh Metadata and interleaved Stage 1/Stage 2](#fresh-metadata-and-interleaved-stage-1stage-2)
- [3. Evaluate a trained snapshot](#3-evaluate-a-trained-snapshot)
  - [VLABench planning with a standard Joint checkpoint](#vlabench-planning-with-a-standard-joint-checkpoint)
  - [EAI symbolic goal evaluation](#eai-symbolic-goal-evaluation)
  - [Validation for a Fresh Metadata or interleaved snapshot](#validation-for-a-fresh-metadata-or-interleaved-snapshot)
  - [Simulator execution and transfer](#simulator-execution-and-transfer)
  - [Safety evaluation](#safety-evaluation)

Run from the repository root in the project’s Python environment. The examples use Bash, including variable assignments and line continuations. For the 8B model, use a CUDA environment with PyTorch, Transformers, PEFT and bitsandbytes. The controller also uses a SigLIP encoder and needs the video dependencies for LeRobot data. Native execution requires the matching simulator, assets and renderer.

## 1. Set up the paths

```bash
JOINT=test_regr.JointEmbodiedAgentInterface
DATA=test_regr/VLABenchAgentInterface/data
MODEL=/path/to/Qwen3-VL-8B-Instruct
OUT=experiments/joint-ce-baseline
RESULTS=experiments/joint-ce-baseline-eval
mkdir -p "$RESULTS"
```

| Input | Expected contents and options |
| --- | --- |
| Planner base model | `--planner-model "$MODEL"` points to the Hugging Face model directory containing the weights, model configuration, tokenizer and image processor. The default model ID is `Qwen/Qwen3-VL-8B-Instruct`. On gpu2 the local copy is under `/home/auszok/models/Qwen/Qwen3-VL-8B-Instruct`. Each snapshot needs its original base model and compatible vocabularies and decoder settings. |
| EAI | Defaults to the combined Behavior and VirtualHome data from `Inevitablevalor/EmbodiedAgentInterface`. For offline runs, pass `--eai-data-path /path/to/eai.parquet` (also CSV, JSON or JSONL). Keep the same row ordering and vocabulary for training and evaluation. |
| VLABench planner training | `--vlabench-planning-dir "$DATA/planning_train"` expects independently generated episodes with their provenance and completed audit. Episodes contain instructions and images under `input/`, plans under `output/` and scene facts under `env_config/`. See the [dataset setup and generation guide](../VLABenchAgentInterface/docs/VLABENCH_DATASETS_GPU2.md). |
| VLABench planner test | `--planning-dir "$DATA/planning"` points to the official evaluation corpus in the same episode layout. The default seed-42 internal split contains 450 test episodes when applied to the full 4,500-episode corpus. A test split of the independent training corpus is a different evaluation. |
| VLABench controller training | `--control-source "$DATA/control"` expects a complete LeRobot dataset snapshot, including its task metadata, parquet records and any referenced video files. Research controller recipes that require `research_control.json` use a qualified control export. The default vision encoder is `google/siglip-base-patch16-224`. |
| Outputs | Use a fresh writable directory for a new run. Run paths, the model and any manifest-referenced data must also be visible inside the container if using Docker. |

To fetch the processed VLABench evaluation corpus and controller demonstrations, use the downloader below. Generate or obtain the independent `planning_train` corpus separately using the dataset guide.

```bash
python -m test_regr.VLABenchAgentInterface.main download \
  --planning-dir "$DATA/planning" --control-dir "$DATA/control"
```

## 2. Train a new snapshot

This example trains the shared Joint planner from the base model and trains the controller with behavior cloning. It saves the initialization and four Stage 1 snapshots.

```bash
python -m "$JOINT.main" train-agent --ce-only \
  --planner-model "$MODEL" --device cuda:0 --seed 42 \
  --vlabench-planning-dir "$DATA/planning_train" --control-source "$DATA/control" \
  --knowledge task --observation-mode visual \
  --stage1-epochs 4 --batch-size 8 --save-initialization --output "$OUT"
```

Choose exactly one primary training profile.

| Profile | What it trains |
| --- | --- |
| `--ce-only` | Full-vocabulary planner cross-entropy and controller behavior cloning. Planner DFA loss, decoding masks and RL are off. |
| `--ce-dfa-only` | DFA-masked planner cross-entropy for EAI and VLABench, with controller behavior cloning. |
| `--ce-dfa-mass-only --ce-dfa-mass-weight 0.5` | Masked cross-entropy plus a penalty on probability outside the allowed token set. Stage 1 validation reports VLABench with and without DFA. |
| `--two-stage --stage2-epochs 3` | Supervised Stage 1, optional controller warm-up, then joint Stage 2. The standard Stage 2 updates the planner with REINFORCE and the controller with PPO. `--stage2-dfa off` switches Stage 2 planner sampling, replay and validation to free decoding. |

For a syntax-only DFA comparison, set `--knowledge grammar` for both training and evaluation. `--ce-only --no-dfa-official` uses anonymous numbered objects and removes name-based button hints. It requires the visual baseline profile and is incompatible with the two masked-CE modes. The historical corpus under `data/planning` requires the explicit `--allow-internal-evaluation-training` opt-in and all 4,500 episodes. Record that configuration as an internal experiment.

The standard trainer writes `joint_stage1_epoch_001.pt` and later epoch files. Stage 2 writes `joint_stage2_epoch_*.pt`, an in-progress `joint_stage2_progress.pt`, and a `joint_stage2_best.pt` when an epoch passes the selection gates. Use `--resume PATH` with the original profile and data to continue. Use `--initialize-from PATH` when starting a new experiment from compatible Stage 1 weights with fresh optimizers. See [checkpoint compatibility and selection](README.md#checkpoints-and-resume).

The standard launcher also exposes `--stage2-planner-update constrained-reinforce` and `constrained-es` for matched frozen-head pilots. These require a verified controller warm-up checkpoint, independent training data and the pilot’s settings. The `--constraint-profile research_v1` configuration uses its own qualified control inputs. See the [training reference](README.md#training-stages) for these advanced settings.

### Fresh Metadata and interleaved Stage 1/Stage 2

This source-only planner recipe needs a qualified frozen `--input-config`. Its paths identify the local Qwen model, Docker image, EAI/VLABench source identity and reference audits, public observations and frozen SigLIP features. The paired observation and feature manifests must cover the same 4,050 historical VLABench train/validation episodes. The interleaved recipe also needs a qualified source simulator scene manifest. See the [source data and audit workflow](transfer/repair/README.md).

Run this launcher on the GPU host with Docker and the pinned model/simulator image available. It selects an unused GPU. This command uses four supervised epochs alternating with four planner REINFORCE epochs through the fixed source executor.

```bash
python -m "$JOINT.transfer.fresh_metadata.launch" \
  --input-config /path/to/frozen-source-config.json \
  --interleave-stage2-source /path/to/qualified-source-scenes/manifest.json \
  --stage2-safety-weight 1 --allow-internal-evaluation-training \
  --output /home/auszok/experiments/joint-interleaved-safety
```

Use weight `0` and a different output directory for the matched control. Weight `1` adds the verified planner-violation objective during Stage 2. Omit the interleave and safety flags for four supervised Fresh Metadata epochs. Its snapshots are `joint_epoch_NNN.pt`. In an interleaved run, odd indices are supervised checkpoints and even indices are RL checkpoints. `--resume-after-stage1 PATH` with a new output directory inherits the archived recipe, including its safety weight.

Other source continuation profiles use `transfer.source_stage2 train` with a frozen Epoch 6 archive, source simulator manifest, external holdout and exclusion manifests. The optimizer choices are `reinforce`, `es`, `es-hybrid` and `replay`. See the [source safety command](transfer/safety/README.md#loss-and-matched-comparison), [decoder-repair training](transfer/repair/README.md) and [target-domain adaptation](transfer/README.md#planner-only-target-reinforcement-learning) for their separate input contracts.

## 3. Evaluate a trained snapshot

### VLABench planning with a standard Joint checkpoint

```bash
CKPT="$OUT/joint_stage1_epoch_004.pt"
python -m "$JOINT.eval_planning" \
  --checkpoint "$CKPT" --planner-model "$MODEL" --device cuda:0 \
  --planning-dir "$DATA/planning" --split test --seed 42 \
  --knowledge task --observation-mode visual \
  --output "$RESULTS/vlabench-task-visual.json"
```

Use a separate report filename per condition. Match the training run’s EAI input, vocabulary and model settings when reconstructing the checkpoint. Choose a profile explicitly so that the comparison identifies what information the planner received.

| Evaluation profile | Flags and inputs |
| --- | --- |
| Unconstrained decoding | `--no-dfa` bypasses DFA masks and keeps the ordinary prompt. `--no-dfa-official` selects the anonymous visual prompt with free decoding. |
| Compiled DFA | `--knowledge grammar`, `causal`, `generic`, `scene` or `task` enables increasingly broad rule groups. `metadata` aliases `task` with the benchmark task identity. `learned` uses predicted task identity and needs `--task-classifier PATH`. |
| Official-style perception | `--knowledge official` uses causal constraints and image-perception rules. Add `--official-perception-policy soft` to make perceptual evidence a soft preference, or `--research-perception off` for the perception-off comparison. This is the Joint evaluator. |
| Metadata or prompt-only knowledge | `--knowledge metadata --observation-mode metadata-assisted` allows privileged scene facts. `--prompt-constraints metadata` is a separate profile that puts the rules and facts in the prompt and uses free decoding. Use it with a compatible prompt-profile snapshot. |
| Held-out tasks and diagnostics | `--split heldout --holdout-tasks LIST` uses the declared task holdout. Report the checkpoint’s verified training exclusions. `--limit`, `--dimension` and the input probes select diagnostic subsets or perturbations. |

The report includes **strict complete-plan match**, generation failures and the **Progress Score** on a 0–100 scale. Progress combines skill recall (SR), parameter recall (PR), skill–parameter recall (SPR) and precise match (PM) as `0.4·SR + 0.4·PR + 0.1·SPR + 0.1·PM`. **Macro** equally averages the six dimension scores (M&T, Spatial, ComSense, Semantic, PhysLaw and Complex) when all six are represented. `legacy_macro_score` uses the two-term SR/PR formula on the 0–80 scale. These scores compare the generated plan against reference labels. Add `--predictions-output PATH` or `--decision-trace PATH` for per-episode predictions or token decisions.

The default uses labels as stored. `--updated-data` scores with the in-memory density corrections. `--paired-density-references` scores the same generated plans against both label sets and requires `--output` or `--predictions-output`.

### EAI symbolic goal evaluation

For a standard Joint checkpoint compatible with the default runtime and controller settings, run the canonical held-out evaluation.

```bash
python -m "$JOINT.utils.paired_eai_eval" \
  --model joint --checkpoint "$CKPT" --backbone "$MODEL" --device cuda:0 \
  --selection canonical-validation --output "$RESULTS/eai-validation.json"
```

Report **goal success** first, followed by goal recall and the number of examples. The canonical validation set contains 88 examples for the standard combined EAI data. The evaluator records per-example temporal progress and domain breakdowns. `mutual-holdout` and `joint-validation-32` are comparison subsets for earlier shuffled-split experiments.

### Validation for a Fresh Metadata or interleaved snapshot

These planner-only snapshots use a different loader. Each supervised epoch saves `epoch_NNN.json` and `validation_NNN/` with canonical and permuted-ID VLABench Progress, pointer accuracy, generation errors and EAI goal results. To run the same validation on a saved snapshot, including an interleaved RL checkpoint, point this command at the original run root and choose its overall epoch number.

```bash
python -m "$JOINT.transfer.fresh_metadata.evaluate" \
  --run-root /path/to/fresh-run --epoch 3 \
  --output "$RESULTS/fresh-epoch-003-validation"
```

For `joint_epoch_004.pt`, use `--epoch 4`. Run in the model environment with the original run’s input paths available, and use a fresh output directory. The command saves `report.json` and the per-condition results under `validation_NNN/`.

### Simulator execution and transfer

A standard Stage 2 Joint checkpoint can be evaluated with its learned controller on fixed-seed VLABench rollouts. Set `NATIVE_CKPT` to that snapshot and match the original training dataset and knowledge profile for checkpoint loading. A positive Stage 2 epoch count enters simulator setup. The assistance-ablation mode exits after evaluation, before any optimizer updates.

```bash
NATIVE_CKPT=/path/to/two-stage-run/joint_stage2_best.pt
python -m "$JOINT.main" train-agent --two-stage \
  --resume "$NATIVE_CKPT" --stage1-epochs 0 --stage2-epochs 1 \
  --planner-model "$MODEL" --device cuda:0 --knowledge task --observation-mode visual \
  --vlabench-planning-dir "$DATA/planning_train" --control-source "$DATA/control" \
  --assist-ablation-rollouts 10 --assist-ablation-modes unassisted \
  --assist-ablation-output "$RESULTS/vlabench-native.json" \
  --output "$RESULTS/vlabench-native-runtime"
```

Use a compatible two-stage checkpoint for that command. Report native task success first, with per-task outcomes, rollout steps and termination diagnostics such as IK failures.

| External evaluation | Supported profiles and metrics |
| --- | --- |
| LIBERO planning | `eval_generalization` uses a frozen episode manifest and compatible standard Joint snapshot. LIBERO supports `none` and `shared-verified`; `full-metadata` is VLABench-only. LIBERO reports abstract goal success, valid-plan rate, generation errors and rule coverage. |
| RLBench planning | `eval_rlbench` requires a frozen manifest and matching calibration receipt. It supports `none` and `shared-verified` and reports plan validity, generation errors and rule coverage. |
| Strict transfer and native execution | The [decoder-repair evaluator](transfer/repair/README.md#executor-aware-shared-dfa) uses its own typed checkpoints and supports `none`, `shared-verified`, `shared-verified-capabilities` and `shared-verified-executor`. The qualified simulator pass reports native task success separately from plan quality. The [LIBERO-Goal and Long guide](generalization/libero_expansion/README.md) includes preparation, calibration, inference, execution and partial-credit commands. See the [transfer campaign guide](transfer/README.md) for frozen LIBERO and RLBench artifacts and executor requirements. |

### Safety evaluation

Evaluate the snapshot first, then audit the saved plans or simulator rollout requests. The standard and Fresh Metadata snapshot validators have no rule-list option. The safety tools use [compiled DomiKnowS rules](transfer/safety/SAFETY_CONSTRAINTS.md) supported by each audit. A [verified evidence profile](transfer/safety/README.md#verified-evidence-profile) supplies scene and motion facts for those rules.

For **LIBERO Spatial and Object**, audit an evaluated snapshot’s saved predictions against the same frozen episode manifest.

```bash
python -m "$JOINT.transfer.safety.libero" \
  --manifest /path/to/frozen-libero-manifest.json \
  --predictions /path/to/predictions.jsonl \
  --output "$RESULTS/libero-safety.json"
```

The audit checks action capability, gripper capacity, holding, and distinct source and destination. Add `--native-scores /path/to/native-scores.json` to include native task successes from matching predictions.

For **VLABench motion**, run these commands in the matching simulator environment. Use the frozen source rollout request and an independently sourced motion-limits JSON. Use new output directories for the evidence and qualification.

```bash
REQUEST=/path/to/native-rollout-request.json
LIMITS=/path/to/verified-motion-limits.json
python -m "$JOINT.transfer.safety.motion_profile" \
  --request "$REQUEST" --limits "$LIMITS" --output "$RESULTS/vlabench-motion-evidence"
python -m "$JOINT.transfer.safety.motion_qualification" \
  --request "$REQUEST" --limits "$LIMITS" \
  --evidence "$RESULTS/vlabench-motion-evidence" --output "$RESULTS/vlabench-motion-audit"
```

**Read the metrics together.** The plan audit reports verified passes, verified violations, unknowns, violation and unknown rates over all plans, and per-rule counts. Guarded executions also count interventions. Motion qualification reports measured rule coverage and outcomes for checks such as joint limits, swept clearance, contact, force, and grasp or release. Interpret those results alongside native task success where available. Zero verified violations with a high unknown rate indicates limited evidence. See the [safety evaluation and evidence guide](transfer/safety/README.md).
