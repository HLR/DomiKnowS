# Unified EAI/VLABench two-stage agent

See the [QuickStart](QuickStart.md) for dataset and model setup, training commands, and snapshot evaluation.
See the [Joint rule revision run](RULE_REVISION_RUN.md) for the matched frozen and adaptive protocol.

This package is the canonical workflow for training EmbodiedAgentInterface
(EAI) and VLABench together. It creates one DomiKnowS root graph, one
Qwen3-VL-8B-Instruct backbone with one 4-bit LoRA adapter, two compact label heads,
and one sequential program lifecycle. The standalone EAI and VLABench CLIs
remain supported for component debugging.

Planning constraints must start as DomiKnowS declarations and be compiled.
Python adapters may supply primitive observations, update observed state, and
execute compiled automata. Handwritten legality checks, token masks, and fallback
constraint implementations are not permitted. Unsupported declarations must
fail explicitly or receive compiler support; they must never fall back to
procedural rules. This applies to executor-capability constraints as well as
task and scene constraints.

The planner uses one shared causal Qwen backbone and separate EAI/VLABench
graph-label heads. Teacher forcing and differentiable trajectory replay each
use one full-sequence forward pass. With a cache-capable backbone, gradient-free
collection prefills the observation once per candidate trajectory and then
passes only newly appended subword tokens through the model using its KV cache.
Candidate trajectories have independent caches. Backbones returning no cache
retain full-prefix decoding; gradient-enabled sampling also retains that path.

Sampling temporarily suspends gradient-checkpoint flags to permit inference
caches, then restores them without changing module train/eval modes. Replay
retains gradient checkpointing and does not reuse detached rollout caches.
Image-expanded token positions and multimodal RoPE offsets are preserved;
text-only rollouts never reuse a previous image's position offsets. EAI updates
report generation/reward progress per sample and policy-gradient replay progress.
Keep `--planner-decoder-hidden-dim` at the saved checkpoint's value for compatibility.

## Combined graph and activation

The root owns a small semantic spine and four sibling subgraphs:

```text
joint_embodied_world
├── embodied_episode
├── embodied_entity
├── embodied_operation
├── EAI world graph
├── VLABench world graph
├── EAI generation graph
└── VLABench generation graph
```

The EAI and VLABench episode, entity, and operation concepts inherit from the
three shared concepts. Domain semantics remain separate: each world graph is
still authoritative for its own actions or skills, roles, transitions,
validation, logical constraints, vocabulary, and checksum. Dataset records
validate these definitions; they do not redefine them.

Before every sequential batch or rollout group, `JointDomainRuntime` enters
`domain_scope("eai")` or `domain_scope("vlabench")`. The scope calls
`root.set_active_concepts(...)` with Concept objects from the selected world
and generation profiles. Required `is_a` ancestors and every graph constraint
concept are added automatically. Inactive properties, sensors, and logical
constraints are skipped. The previous domain is restored on normal exit and
on exceptions; the outermost scope restores the default in which all concepts
are active.

Names and Concept objects may be mixed through
`runtime.activate_domain(domain, extra_concepts=...)`. Equal short names in
sibling generation graphs use qualified names internally, while the runtime
uses Concept identity to avoid process-global naming suffix problems.

Activation is mutable graph state. `domain_scope` holds a reentrant lock for
the entire scope, so joint execution is serialized. Do not run two domain
updates concurrently against the same runtime. Switching domains never
rebuilds the graph, program, model, heads, controller, or optimizers.

## Training stages

For a supervised cross-entropy baseline without DFA enforcement or RL, run:

```bash
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --ce-only \
  --stage1-epochs 5 --output test_regr/JointEmbodiedAgentInterface/checkpoints_ce_only
```

Use the same data paths, split/holdout settings, seed, model, domain weights,
and Stage 1 training budget as the two-stage comparison. `--ce-only` replaces
`--two-stage`: it overrides the DFA-loss setting to `off`, uses unrestricted
decoding for both EAI and VLABench validation, skips the DFA-mass diagnostic,
and stops after restoring the selected Stage 1 checkpoint. It disables Stage 2
and the extra controller warm-up even if their step/epoch flags are supplied.
Planner updates use plain teacher-forced cross entropy (padding after the
first EOS is ignored); Stage 1 controller behavior cloning, domain weighting,
PCGrad, and EAI supervised warm-up retain their usual settings. Graphs and
DFAs are still built for runtime/checkpoint compatibility, but DFA losses and
decoding constraints do not influence this baseline.

Epoch checkpoints remain `joint_stage1_epoch_XXX.pt`; the final
`stage1-complete` log identifies the selected checkpoint. Metrics record
`training_mode: ce-only` and `decoding: free`. Resume with `--ce-only --resume
<stage1-checkpoint>` and a larger total `--stage1-epochs` as needed. For a
baseline trained entirely with CE, start fresh or resume a CE-only checkpoint;
resuming a DFA-trained Stage 1 checkpoint is a warm start. Stage 2 and controller
warm-up checkpoints are rejected in CE-only mode. When evaluating the saved
baseline with `evaluate-planning`, include `--no-dfa` for free decoding.

For the same anonymous object-list prompt used by official knowledge, without
DFA losses, decoding masks, or image-perception inference, add
`--no-dfa-official` (also accepted as `-no-dfa-official`):

```bash
python -m test_regr.JointEmbodiedAgentInterface.main train-agent \
  --ce-only --no-dfa-official --stage1-epochs 5 --output /path/to/new_run

python -m test_regr.JointEmbodiedAgentInterface.eval_planning \
  --checkpoint /path/to/checkpoint.pt --split test --no-dfa-official
```

To isolate the auxiliary perception pipeline while retaining constrained decoding:

```bash
python -m test_regr.JointEmbodiedAgentInterface.eval_planning \
  --checkpoint /path/to/checkpoint.pt --split test \
  --knowledge official --research-perception off
```

This diagnostic keeps images, numbered objects, grammar and causal rules. It
does not run the auxiliary perception model. Missing visibility and candidate
evidence remain unknown, so the corresponding official rules do not exclude
objects. Omit `--research-perception off` for the standard official setting.

For image-derived object guidance without hard visibility/candidate exclusions:

```bash
python -m test_regr.JointEmbodiedAgentInterface.eval_planning \
  --checkpoint /path/to/checkpoint.pt --split test \
  --knowledge official --official-perception-policy soft
```

Joint keeps its legacy evidence policy unless soft is explicitly selected. The
soft policy preserves images and anonymous pointers, applies bounded preferences
only at object decisions, and uses the same distribution for RL sampling and
replay. A changed training policy requires a new experiment; exact resumes reject
policy changes. See [official grounding and reference review](../VLABenchAgentInterface/official/README.md)
for optional frozen-model verification, independent calibration, and separate
adjudicated-reference scoring. The trained Joint evaluator remains distinct from
the frozen native official baseline.

The `--no-dfa-official` flag is also available on `main evaluate-planning`. With `train-agent
--two-stage`, it preserves the configured RL stage while disabling Stage 1
planner DFA losses and Stage 2 DFA sampling/replay masks. Training still requires
a mode (`--ce-only` or `--two-stage`) and the existing dataset-lineage checks.
Explicit masked-CE modes, non-grammar knowledge, metadata-assisted observations,
compiled losses and image perception conflict with this option and are rejected.

Only the rendered object list changes: names become `numbered object i`, so the
name-based answer-button directive is omitted. Instructions, images, canonical
entity tables, reference plans and scoring pointers remain unchanged. Existing
`--no-dfa` retains its named-object prompt. Evaluation reports record
`no_dfa_official` and `planner_input_protocol`; joint checkpoints record the input
protocol and reject training resumes that silently change it. Use
`--initialize-from` for a new experiment from a compatible named-object Stage 1
checkpoint, and repeat the flag when resuming anonymous-object training.

For CE training with DFA-constrained validation instead, the lower-level
combination is `--two-stage --stage1-dfa-loss off --stage2-epochs 0`.

Visual causal decoding aligns label positions to the processor's expanded
image/text input, including multi-token label strings. Checkpoints from before
this alignment repair learned from incorrect hidden-state positions; start a
fresh run for a valid baseline. Earlier default epochs also stopped at the
smaller domain size (350 updates for 3,600 VLABench training examples). The
current default covers the larger planner dataset once per epoch; use an
explicit round count when reproducing a historical update budget.

For DFA-masked cross-entropy training on **both EAI and VLABench**, without
RL or primal-dual training, run:

```bash
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --ce-dfa-only \
  --stage1-epochs 5 --output test_regr/JointEmbodiedAgentInterface/checkpoints_ce_dfa_only
```

`--ce-dfa-only` replaces `--two-stage` or `--ce-only`. It restricts the
teacher-forced CE softmax to DFA-allowed labels in both domains and keeps
DFA-constrained validation. It overrides the Stage 1 DFA-loss/domain/weight
options to enable masked CE for both domains with zero allowed-mass and
primal-dual weights and no primal-dual programs or multiplier optimizers.
The existing lookahead-domain setting still applies (VLABench by default).
Lookahead uses the same total generation budget as decoding (EAI max steps,
or `max_operations * 5 + 1` for VLABench), even for shorter gold plans.
It does not use the known gold-plan length to force EOS during training;
the model must learn to prefer stopping over any legal continuation.
If a gold target is disallowed, that step uses full-softmax CE and is counted
in `masked_ce_misses`, as in the existing masked loss.

This mode disables Stage 2 and extra controller warm-up, retains Stage 1
controller behavior cloning, domain weighting, PCGrad, and EAI supervised
warm-up, and rejects Stage 2 assist ablations. Checkpoint metrics record
`training_mode: ce-dfa-only` and `decoding: dfa`; DFA-mass diagnostics remain
available. Resume with `--ce-dfa-only --resume <stage1-checkpoint>` and a
larger total `--stage1-epochs`. Only Stage 1 checkpoints are accepted; use a
fresh run or a checkpoint from this mode for an entirely CE-with-DFA run.
Evaluate the checkpoint with the default DFA decoding in `evaluate-planning`.

To retain useful unmasked logits while using DFA-masked training, use a separate
supervised mode:

```bash
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --ce-dfa-mass-only \
  --ce-dfa-mass-weight 0.5 --knowledge grammar --stage1-epochs 4 \
  --initialize-from /path/to/ce_stage1_checkpoint.pt \
  --stage1-eai-warmup-steps 0 --output /path/to/new_run
```

Its loss is masked CE plus `weight * -log(allowed probability mass)` at every
teacher-forced step in both domains. For allowed targets, weight 0.5 is an equal
blend of masked and full-vocabulary CE; weight 1 is full-vocabulary CE. The
original `--ce-dfa-only` baseline retains zero mass weight. Neither mode runs
primal-dual training or RL; Stage 1 controller behavior cloning remains enabled.

`--initialize-from` loads compatible Stage 1 weights with fresh optimizers and
starts epoch numbering at zero. It preserves checkpoint lineage and cannot be
combined with resume options. For an interrupted run, use `--resume` instead.
Each mass-mode epoch saves both DFA and no-DFA VLABench validation metrics, the
mass weight, and initialization provenance. Checkpoint selection uses the lower
of the two complete-plan accuracies alongside EAI goal success. Dataset and
checkpoint compatibility checks still apply.

Stage 1 constructs one `JointSolverPOIProgram(SolverPOIProgram)` with both
sensor branches attached. Each round performs one EAI update and one VLABench
update, giving the domains equal weight:

1. EAI teacher-forced exact action/entity sequence learning with EOS-masked
   cross entropy.
2. VLABench teacher-forced compact graph-token plan learning with EOS-masked
   cross entropy, followed by one controller behavior-cloning update.

The two planner losses are differentiated together. Conflicting gradients on
shared Qwen/LoRA parameters are projected with PCGrad and the pair produces
one optimizer step, so update order cannot let one domain immediately
overwrite the other. Domain-only decoders retain their own gradients. The
controller is updated only during the VLABench turn. An epoch defaults to the
larger planner loader length, covering both domains and cycling/reshuffling
the smaller domain while preserving one update per domain per round; override it
with `--stage1-rounds-per-epoch`. Stage 1 checkpoint selection first maximizes
the minimum of EAI goal success and VLABench strict complete-plan equality, then their
mean, EAI recall, VLABench validity, and validation loss. The EAI exploration
gate is checked before Stage 2.

### Interpreting planning accuracy and generalization

`strict_plan_match` is the fraction of complete ordered canonical plans that
equal the reference after grounding object pointers to scene names. Extra,
missing, reordered operations and changed parameters fail this metric.
It measures parsed plan equality; simulator success and raw token equality
are separate questions.

`graph_pm` is mean partial dependency-graph match in `[0, 1]`, corresponding
to benchmark PM on a `[0, 100]` scale. PM can award full credit to a prediction
with extra actions. The historical `exact_graph_match` field remains for old
consumers as the reward-side PM score; do not call it complete-plan accuracy.
Official benchmark components and weights are unchanged. Newly evaluated
Stage 1 checkpoints are ranked using `strict_plan_match`; legacy partial-PM
metrics are not compared against strict metrics when resuming training.

The default deterministic episode split shares tasks and often plan templates
between training and validation. Use task holdouts for an unseen-task study,
starting with a fresh training run:

```bash
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --ce-only \
  --holdout-tasks default --stage1-epochs 5 --output checkpoints_ce_holdout
python -m test_regr.JointEmbodiedAgentInterface.eval_planning \
  --checkpoint checkpoints_ce_holdout/joint_stage1_epoch_004.pt \
  --holdout-tasks default --split heldout --no-dfa --audit-probes \
  --output heldout_audit.json
```

Use the selected checkpoint reported at training completion in place of the
last-epoch example above. `--audit-probes` evaluates the same selected episodes
with original inputs, no images, shuffled images, and permuted entity tables
(with reference pointers remapped). Reports include strict scores and drops
relative to original inputs. Small or zero drops warrant investigating text,
entity-name and template shortcuts; these probes alone do not prove leakage.

Reports label the evaluation scope and record whether the requested tasks
were verifiably excluded throughout joint training. Requesting `--split heldout`
at evaluation does not establish that fact for a checkpoint previously trained
on those tasks. Legacy checkpoints and unverified resume histories remain
explicitly unverified. These are statements about joint fine-tuning, not the
backbone's pretraining data.

After the selected Stage 1 checkpoint is restored, the controller receives a
dedicated behavior-cloning warm-up (20,000 updates by default) without changing
either planner head or the shared LoRA. This is intentionally separate from
the balanced domain rounds so extra controller supervision does not increase
VLABench planner weight. Pose supervision uses wrapped local deltas normalized
by the same translation/rotation scales as the deployed controller, rather
than regressing absolute end-effector coordinates. The completed warm-up is saved as
`joint_controller_warmup.pt`; resume from that file skips both Stage 1 and the
already-completed warm-up. Configure or disable it with
`--controller-warmup-steps N` (use `0` to disable).

Stage 2 constructs one
`JointReinforcementProgram(ReinforcementProgram)` over the same root and the
exact same `JointQwenVLPlanner`. Fresh Stage 2 runs use
`--stage2-parameter-policy freeze_inactive`: shared trainable Qwen/LoRA parameters
and the active domain head learn, while the inactive head and frozen base weights
remain fixed. `freeze_shared` remains available for historical ablations.

Fresh Stage 2 runs also use `--stage2-planner-kl-weight 0.05`,
`--stage2-planner-reward success-gated`, and
`--stage2-reference-replay-per-update 2`. The KL term preserves the frozen
Stage 2 initialization policy (the selected CE policy for a CE-to-RL run).
It compares full allowed-label distributions at each replayed prefix, including
unchosen actions. Policy-gradient and KL terms use a consistent per-token scale.
It still executes when EAI rewards are identical and their
centered policy-gradient advantages are zero; no artificial reward differences
are introduced. Two additional training observations per domain update are
cycled by task, using frozen-policy-generated prefixes rather than gold plans.
Validation/test observations never enter this reference replay. The reference
stores only optimizer-owned trainable parameters on CPU, not another 8B backbone.
Replay disables dropout while retaining activation checkpointing for backward.

Success-gated planner credit clips positive returns from unsuccessful or invalid simulator
episodes to zero, preserving negative rejection penalties. The controller keeps
its dense motion-progress rewards and PPO objective. This prevents partial motion
progress alone from reinforcing a failed high-level plan, but does not solve
planner/controller credit assignment or guarantee an improvement in Macro.
All CE/BC anchor weights can remain zero: KL replay uses no reference labels.
Existing fixed-seed execution and EAI retention gates remain in force.

Epoch and progress checkpoints save the frozen reference, its content fingerprint,
KL weight, reward policy, and reference-replay cursors. Resumes restore these
settings and reject changes; historical Stage 2 checkpoints without this state
retain their original dense-reward/no-KL behavior. Start a new run from a selected
CE checkpoint to adopt the fix. For a fresh legacy-objective ablation, set
`--stage2-planner-kl-weight 0 --stage2-planner-reward dense
--stage2-reference-replay-per-update 0`.

To run Stage 2 RL without DFA activation, use `--stage2-dfa off` (default:
`on`). This applies to both EAI and VLABench planner sampling, differentiable
log-probability replay, rollout evaluation, and Stage 2 planning validation.
Task-pattern DFA wrappers, productive-DFA filtering, and DFA acceptance checks
are bypassed. Every vocabulary label is available until EOS or the configured
generation limit. Schema validation, graph-constraint checks, rewards,
controller PPO, supervised anchors, simulator safety, and existing exploration
and preflight gates retain their normal behavior. Graphs/DFAs are still built
for checkpoint compatibility; the flag disables their use in Stage 2 decoding.

Start Stage 2 from a selected Stage 1 checkpoint with:

```bash
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --two-stage \
  --resume path/to/joint_stage1_epoch_002.pt --stage1-epochs 0 \
  --stage2-dfa off --stage2-epochs 3 --output checkpoints_rl_no_dfa
```

The normal controller BC warm-up runs before RL if needed; use a
`joint_controller_warmup.pt` checkpoint to reuse an already warmed controller,
or explicitly set `--controller-warmup-steps 0` to skip it. Stage 1 settings
are independent of `--stage2-dfa`, so a new two-stage run can use constrained
supervision followed by unconstrained RL, or `--stage1-dfa-loss off` for plain
CE followed by unconstrained RL. Do not use `--ce-only`/`--ce-dfa-only` when
requesting Stage 2: those modes intentionally stop after supervision.

Stage 2 epoch/progress checkpoints record `metrics.stage2_dfa`. Resume them
with the same setting (`--stage2-dfa off` for an unconstrained run); old
unmarked Stage 2 checkpoints are treated as DFA-on. To change the setting,
start a new Stage 2 run from Stage 1/controller-warm-up weights rather than
mixing different sampling policies in a resumed run. Evaluate a DFA-off
checkpoint separately with `evaluate-planning --no-dfa`.

For reward-only updates, disable the supervised anchors with
`--stage2-eai-anchor-weight 0 --stage2-planner-anchor-weight 0
--stage2-controller-bc-weight 0`. Use `--dagger-weight 0` to disable the
controller's auxiliary imitation loss, and `--controller-warmup-steps 0`
when no additional behavior-cloning phase is wanted.

With the default DFA-on setting:

1. EAI samples eight prefix-conditioned, DFA-masked trajectories. Its
   SimpleTL/final-state/world-constraint reward trains the planner with
   REINFORCE, plus a `0.5` teacher-forced EAI anchor.
2. VLABench performs eight simulator rollouts. Each replan samples four
   constrained graph plans. Simulator return-to-go trains the planner with
   REINFORCE plus a `0.25` supervised planner anchor. Controller actions use
   PPO/GAE with a `0.25` behavior-cloning anchor. Fresh runs additionally use
   the frozen-policy KL and success-gated planner credit described above.

The controller uses the official LeRobot `task_index` for all 128 language
instructions from `meta/tasks.parquet`; it does not collapse distinct target
objects into a shared primitive-pattern ID. It also consumes the active
graph-plan skill and operation position. The entity slot stays on its padding
row because demonstrations do not provide stable segmentation-to-graph
pointer labels. Stage 1
derives the operation from normalized demonstration phase; Stage 2 uses the
simulator progress cursor with normalized episode phase as a fallback when
progress remains flat. During rollout, the environment
instruction must resolve to exactly one of those IDs before controller
execution. The controller uses tanh-transformed Normal distributions for six end-effector coordinates, a
Bernoulli gripper, learned log standard deviation, and a value head. Its actor
predicts bounded local xyz/Euler increments and cumulatively integrates them
around the last observed end-effector pose. The public actions remain absolute
coordinates, but a biased head therefore cannot make the robot repeatedly
walk toward one remote, unreachable pose. Translation and rotation use
separate exploration-noise scales. It runs four-action receding-horizon chunks. Each
`[x,y,z,roll,pitch,yaw,gripper]` action is converted with
`get_qpos_from_ee_pos`; the binary gripper becomes two `0.04` (open) or `0.0`
(closed) finger commands. PPO uses `gamma=0.99`, GAE `lambda=0.95`, clip
`0.2`, two epochs, value weight `0.5`, and entropy weight `0.01`. The
controller switches from the `3e-4` BC rate to a fresh-moment `3e-5` RL rate
before Stage 2. A trust-region rollback halves that rate for the next update.
The critic is bounded to `[-1,1]`, uses clipped return targets and Smooth L1
loss, and cannot backpropagate through the actor's shared features. A batch
with zero total simulator return trains only the critic; PPO, entropy,
feasibility, and the `0.05` BC anchor cannot change its actor. Mixed-return
batches contrast successful and unsuccessful valid executions, and a singleton
positive advantage remains uncentered so sparse success is preserved.
PPO stores the bounded sampled action and its change-of-variables-corrected
log probability. Likelihood ratios are bounded before exponentiation, and every
actor-changing objective is checked with the standard nonnegative approximate
KL, `exp(log_ratio) - 1 - log_ratio`, using a default target of `0.03`; the
maximum absolute per-action log ratio remains a separate safety bound. This
avoids treating ordinary signed probability redistribution as policy collapse.
Every Stage 2 update records accepted PPO epochs, rollback status, approximate
KL, actor parameter-delta L2, and whether actor parameters actually changed.
Rollout summaries also report deterministic assist steps, assisted-episode
rate, and success among episodes that used zero deterministic assist steps.
The default `--execution-assistance train-only` permits those helpers only for
training collection and forcibly disables them during fixed-seed evaluation,
so reported evaluation success is controller-only. `on` is an assisted-system
ablation and `off` disables assistance in both phases.

`--assist-components` selects which scripted helper families run while
assistance is enabled: `orientation` (the expert grasp orientation that
replaces the policy's rotation during the pick), `approach` (the xyz blend
toward the live grasp keypoint), `skills` (scripted press, pour, pull, lift,
place, insert) and `latch` (grasp latch and kinematic attachment). The default
`all` is the historical behaviour. Leaving out `orientation` executes the
policy's own grasp orientation, so PPO credit applies to the action that
produced the reward, and the expert orientation step is stored as a supervised
DAgger label instead (`orientation_label_steps` in the rollout diagnostics).
The `add_condiment` pick keeps its adapter-defined orientation in every mode.

To measure how much each family contributes to success, evaluate a trained
checkpoint on identical fixed-seed scenes under several modes (no training
runs). Results include Wilson 95% intervals and an exact McNemar test of each
mode against the first one:

```powershell
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --two-stage `
  --resume test_regr\JointEmbodiedAgentInterface\checkpoints\full_384_gpu4\joint_stage2_epoch_002.pt `
  --assist-ablation-rollouts 10 `
  --assist-ablation-modes unassisted,orientation_only,no_orientation,full
```

The report is written to `assist_ablation.json` in the output directory. Modes
are `unassisted`, `orientation_only`, `approach_only`, `orientation_approach`,
`no_orientation`, `no_latch`, `full`, or a custom `a+b` component list.
An infeasible action is retried at smaller Cartesian scales. If all scales
fail, the unchanged observation is resampled up to three consecutive chunks
by default before the rollout is IK-truncated; each rejection remains negative
feasibility evidence for the controller.
Online actions are limited to 2 cm translation and 0.10 radians rotation per
simulator step before IK. IK uses a practical `5e-3` convergence tolerance and
up to 200 iterations. These defaults are configurable through
`--max-position-step`, `--max-rotation-step`, `--ik-tolerance`, and
`--ik-max-steps`.

Constraint-invalid plans never reach the controller. Non-finite actions receive
zero and are not sent to the environment. An IK failure is retried at `0.5`,
`0.25`, and `0.125` of the bounded delta. A hold-position command is not
misreported as recovery; exhausted retries reject that sampled action. Recovery
and truncation counts are reported per task, and a feasibility penalty targets
the exact fully rejected action rather than an executable chunk prefix.

## Reward separation

EAI reward and VLABench simulator reward are never added, averaged, or
substituted for each other. Each reward creates a policy-gradient loss only
inside its active domain scope. Dynamic activation controls graph execution;
it does not isolate trainable tensors. Stage 1 therefore applies PCGrad to the
shared Qwen/LoRA gradients, and Stage 2 freezes the shared Qwen/LoRA by default.
If `--no-stage2-freeze-shared-backbone` is selected, alternating optimizer
steps again create explicit cross-domain gradient coupling even though graph
activation remains correct.

For EAI, the reward is computed from the task `tl_goal`, predicted temporal
state, and applicable EAI world constraints. Its `0.5` teacher-forced term is
a separate loss, not part of the reward.

For VLABench, each controller chunk stores
`0.25 * delta_progress + 0.10 * delta_intention`, plus a transient graph-operation
potential when progress advances the active plan cursor. The terminal correction adds
success, efficiency, and initial-score terms so the stored rewards telescope
exactly to the final simulator formula:

```text
clip(0.60 * success
   + 0.25 * final_progress
   + 0.10 * final_intention
   + 0.05 * efficiency, 0, 1)
```

Planner decisions receive simulator return-to-go. Reference-plan similarity
remains an evaluation metric and is not blended into Stage 2 reward. The
`0.1` planner and `0.05` controller anchors are supervised losses, not reward
components.

## Data paths and canonical command

Run commands from the repository root. Defaults are relative to the source
tree, not a drive-specific `D:\datasets` directory:

```text
test_regr/VLABenchAgentInterface/data/planning
test_regr/VLABenchAgentInterface/data/control
test_regr/JointEmbodiedAgentInterface/checkpoints
```

Download VLABench processed data first with the standalone downloader:

```powershell
python -m test_regr.VLABenchAgentInterface.main download `
  --planning-dir test_regr\VLABenchAgentInterface\data\planning `
  --control-dir test_regr\VLABenchAgentInterface\data\control
```

The EAI, VLABench, and Joint planner defaults now use the same
`Qwen/Qwen3-VL-8B-Instruct` base model. On GPU2, download it once to a
persistent host path shared with the `vigorous_easley` container:

```bash
docker exec vigorous_easley /opt/dominows/venv/bin/hf download \
  Qwen/Qwen3-VL-8B-Instruct \
  --local-dir /home/auszok/models/Qwen/Qwen3-VL-8B-Instruct \
  --max-workers 4
```

The September 20 GPU2 download completed at that path. Pass
`--planner-model /home/auszok/models/Qwen/Qwen3-VL-8B-Instruct` to use
those files without fetching the model again. The three workflows share
the base model files, not a trained adapter or a checkpoint. Start a fresh
output directory when changing backbones; checkpoints from Qwen2.5-VL or
text-only Qwen3-8B cannot be resumed as Qwen3-VL-8B runs. The EAI standalone
CLI also requires `--baseline-model causal-lm --use-lora` to select this
backbone; its tiny-transformer debugging default is unchanged.

For a quick model-loading check on GPU2, run inside the container:

```bash
python -m test_regr.smoke_common_backbone --component joint \
  --model-path /home/auszok/models/Qwen/Qwen3-VL-8B-Instruct
```

Canonical joint training uses all EAI data, all ten VLABench tasks, five
Stage 1 epochs, a 20,000-step controller BC warm-up, three Stage 2 epochs, and
equal round-robin scheduling:

```powershell
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --two-stage
```

On GPU2, add `--planner-model
/home/auszok/models/Qwen/Qwen3-VL-8B-Instruct` and choose a fresh
`--output` directory to load the downloaded files and avoid legacy
checkpoint collisions.

Dataset indexing, model initialization, Stage 1 rounds, Stage 2 domain turns,
and simulator rollouts emit flushed, newline-based progress. The messages
remain visible when both streams are redirected to a file and followed with
`tail -f`; they do not depend on terminal cursor control.
Each Stage 2 epoch reports VLABench `episodes`, `successes`, `success_rate`,
`valid_rate`, mean return, mean steps, IK failures/recoveries, IK truncation,
and execution completion separately for every task, in
addition to the aggregate metrics. This makes a success rate concentrated in
one task visible instead of presenting it as broad multi-task performance.
Control-video decoding uses a per-task LRU capped at eight TorchCodec decoders,
preventing full shuffled runs from exhausting the process file-descriptor
limit. The cap is configurable with `--video-decoder-cache-size`.

By default, training runs three fixed-seed simulator rollouts per task before
RL and after every Stage 2 epoch. Checkpoint ranking and acceptance use these
evaluation rollouts; the update-producing rollouts remain under
`vlabench_training` in the checkpoint metrics. Override the default with
`--stage2-eval-rollouts-per-task`, or set it to `0`
for a fast diagnostic run that intentionally uses training-rollout metrics.
The pre-RL evaluation is also a controller preflight: by default it requires at
least a `0.01` positive-return rate and no more than `0.50` IK truncation.
Failure writes `stage2-skipped` before any multi-hour RL epoch. Success and
task-coverage thresholds remain available but default to zero because the
fixed-seed baseline remains too small for a definitive statistical claim.
Joint Stage 2 also applies baseline-relative regression gates. By default an RL
checkpoint must match or exceed fixed-seed Stage 1 VLABench success
(`--stage2-max-baseline-success-regression 0.0`) and EAI success
(`--stage2-max-eai-success-regression 0.0`), while EAI recall may fall by at
most `0.02` (`--stage2-max-eai-recall-regression`). A regression aborts the
remaining epochs and restores the prior eligible checkpoint. The planner and
controller retain stronger Stage 1 anchors by default
(`--stage2-planner-anchor-weight 0.25`, `--stage2-controller-bc-weight 0.25`).
Configure these values explicitly when running controlled ablations.

Joint uses the same ordered 80/20 EAI split as the standalone EAI workflow and
scores the complete 88-example holdout by default. `utils/paired_eai_eval.py` can
score any retained standalone or Joint checkpoint on those exact row identities
with `--selection canonical-validation`, including decoded actions and missed
goal facts for every failure.

Configure these thresholds with the `--stage2-preflight-*` options. Setting
evaluation rollouts to zero intentionally disables this gate.

Override the relative paths when necessary:

```powershell
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --two-stage `
  --eai-data-path path\to\eai.json `
  --vlabench-planning-dir path\to\planning `
  --control-source path\to\control `
  --env-factory test_regr.VLABenchAgentInterface.simulation.environment:create_environment
```

The official VLABench Python 3.10 simulator environment is required for real
Stage 2 rollouts. Regression tests use a deterministic fake environment.

Component debugging commands remain available:

```powershell
python -m test_regr.EmbodiedAgentInterface.main --help
python -m test_regr.VLABenchAgentInterface.main train-planner --help
python -m test_regr.VLABenchAgentInterface.main train-controller --help
python -m test_regr.VLABenchAgentInterface.main train-agent --help
```

## Checkpoints and resume

Every epoch writes a resumable joint checkpoint, and every Stage 2 round
atomically refreshes `joint_stage2_progress.pt`. It identifies the immutable
shared backbone through its checked model configuration and stores its
trainable LoRA parameters once, both label heads, controller and value head,
both optimizer states, stage, epoch, round-robin cursor,
Python/NumPy/Torch/CUDA RNG states, both vocabularies and DFA configurations,
activation-profile version, model configuration, and the individual and
combined domain checksums. Frozen bitsandbytes NF4 base weights and their
loader-specific quantization buffers are reconstructed from the configured
backbone instead of being duplicated in every epoch checkpoint.
The progress checkpoint additionally records the next round, accumulated
training metrics, and any previously eligible best epoch. Resuming it does not
repeat completed simulator rollouts; if interruption occurs after the last
round but before evaluation, resume performs the missing evaluation and epoch
checkpoint.

An epoch is eligible to become `joint_stage2_best.pt` only when its aggregate
VLABench rollout success is at least `0.10`, at least three task families have
a success, and no more than `0.25` of rollouts terminate at IK. Configure these
acceptance gates with `--stage2-min-vlabench-success-rate`,
`--stage2-min-successful-tasks`, and `--stage2-max-ik-truncation-rate`.
Epoch checkpoints are always written even when they miss a gate. If every epoch misses them, training reports
`stage2-best-skipped` and does not label a weak epoch as the best model.
If fixed-seed VLABench evaluation loses the preflight task-signal or feasibility
gate, Stage 2 aborts remaining epochs and restores the last eligible Stage 2
checkpoint or the Stage 1/controller-warm-up checkpoint. That failed epoch is
kept for diagnosis but marked non-resumable by the checkpoint loader.

The controller-only warm-up additionally writes
`joint_controller_warmup.pt`. When resuming an existing Stage 1 checkpoint,
the warm-up runs before Stage 2. If the process stops later, resume the warm-up
checkpoint to avoid repeating those controller updates.
Joint checkpoint version 8 rejects older Stage 2 checkpoints, whose controller
updates include trajectories collected before the robot-frame rollout bridge.
It also rejects current Stage 2 epoch checkpoints that failed their fixed-seed
retention gate. Older Stage 1 and controller-warm-up checkpoints remain valid
resume sources.

Resume with:

```powershell
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --two-stage `
  --resume test_regr\JointEmbodiedAgentInterface\checkpoints\joint_stage1_epoch_004.pt
```

After warm-up has completed, prefer:

```powershell
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --two-stage `
  --resume test_regr\JointEmbodiedAgentInterface\checkpoints\joint_controller_warmup.pt
```

During Stage 2, prefer the latest round checkpoint after an interruption:

```powershell
python -m test_regr.JointEmbodiedAgentInterface.main train-agent --two-stage `
  --resume test_regr\JointEmbodiedAgentInterface\checkpoints\joint_stage2_progress.pt
```

Loading rejects a checkpoint when either domain definition, vocabulary, DFA,
activation profile, graph-decoder architecture, controller action
representation, or model configuration
differs. Checkpoints created before graph-decoder version 1 cannot be resumed
because their prefix-reprompt label heads have incompatible parameters.
Checkpoints created with the former unconstrained absolute-pose, unbounded
sample distribution, or non-plan-conditioned controller may
be resumed only from Stage 1. Loading resets that obsolete policy head and its
optimizer moments, then the configured controller warm-up retrains the local
chunk head and language/graph-operation embeddings. An old `joint_controller_warmup.pt` or Stage 2 checkpoint is
rejected because it has already crossed the migration boundary.
The physically scaled delta-BC objective is likewise compatibility-versioned:
an older Stage 1 or structurally compatible warm-up checkpoint resets and
re-warms the controller, while an older Stage 2 checkpoint is rejected rather
than silently retaining the absolute-coordinate objective.
Controller migration rejects `--controller-warmup-steps 0` because proceeding
with the reset, untrained action head would invalidate the simulator run.
Checkpoints with the correct language-conditioned actor but the former
unbounded critic are migrated at any stage by resetting only the critic and
controller optimizer moments; the learned action policy is preserved.
Standalone EAI and
VLABench checkpoints continue to work with their original CLIs but are not
joint checkpoints and cannot be resumed directly here. Activation is reset to
all concepts after restoration.

## Full VLABench planning test

Run from the repository root (`/workspace` inside the gpu2 Docker container).
The following Bash command evaluates the full 450-episode test split with the
original labels and visual QA. It assumes the planning dataset has its original
annotations; the server's main dataset was restored to this state.

```bash
CUDA_VISIBLE_DEVICES=2 python \
  -m test_regr.JointEmbodiedAgentInterface.eval_planning \
  --checkpoint test_regr/JointEmbodiedAgentInterface/checkpoints/joint_stage2_best.pt \
  --planning-dir test_regr/VLABenchAgentInterface/data/planning \
  --split test \
  --seed 42 \
  --device cuda:0 \
  --allow-planning-schema-migration \
  --observation-mode visual \
  --decision-trace test_regr/JointEmbodiedAgentInterface/results/original_labels_visual.decisions.jsonl \
  --output test_regr/JointEmbodiedAgentInterface/results/original_labels_visual.json
```

| Parameter | Meaning |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=2` | Selects physical GPU 2. Choose an available GPU; it is exposed to this Python process as `cuda:0`. |
| `--checkpoint` | Loads the trained joint checkpoint. Evaluation does not train or overwrite it. |
| `--planning-dir` | Dataset root containing the dimension/task/episode directories. Default scoring uses the reference labels stored here. |
| `--split test` | Evaluates the complete test partition. Do not add `--limit` or `--dimension` when reporting the full test. The current 4,500-episode collection yields 450 test episodes. |
| `--seed 42` | Reproduces the deterministic data partition and seeds generation. Changing it can change which episodes belong to the test split. |
| `--device cuda:0` | Uses the first GPU visible to the Python process, physical GPU 2 in this command. |
| `--allow-planning-schema-migration` | Allows the audited compatibility migration from the older champion's planning schema to optional push destinations and the longer operation budget. It does not modify checkpoint weights or bypass arbitrary incompatibilities. Current-schema checkpoints do not need it. |
| `--observation-mode visual` | Default QA input mode: the VLM chooses physical-property answers from images, instructions, and the existing scene/entity interface. Additional property metadata does not select the answer. Grounded Complex task constraints remain active; this is not an image-only planner. |
| `--decision-trace` | Optional JSONL output of token logits, allowed tokens, raw argmax, selected tokens, and immediate rule rejections. Completion pruning is labeled separately when no immediate violated rule is identified. It does not change decoding. |
| `--paired-density-references` | Generate each plan once and score the identical prediction against original and in-memory corrected density references. Requires `--output` or `--predictions-output`; cannot be combined with `--updated-data`. |
| `--predictions-output` | JSONL records containing predictions, entity tables, both references and scores, and an inference-input fingerprint. With paired references, defaults to the report filename with `.predictions.jsonl`. |
| `--output` | Saves the aggregate metrics, dimension breakdown, generation failures, observation mode, and label protocol to JSON. Use a different filename for each condition. |
| `--updated-data` | Default. Computes corrected density scoring labels in memory. Use `--original-labels` to score stored labels. Images, instructions, decoder grounding, and disk data remain unchanged. Alias: `--updated-labels`. |

Observation mode and scoring labels are independent. To run another condition,
change the flags below and use the corresponding output/trace filename stem:

| Scoring labels | Observation flags | Filename stem |
| --- | --- | --- |
| Original, as stored | `--observation-mode visual --original-labels` | `original_labels_visual` |
| Original, as stored | `--observation-mode metadata-assisted --original-labels` | `original_labels_metadata_assisted` |
| Corrected density labels | `--observation-mode visual --updated-data` | `updated_labels_visual` |
| Corrected density labels | `--observation-mode metadata-assisted --updated-data` | `updated_labels_metadata_assisted` |

Metadata-assisted mode can use extra scene material/shape facts and independently
supplied property observations to constrain QA answers. Report it separately
from visual mode when comparing methods with different inputs. Missing facts
are disclosed; the mode does not create missing reflectance observations.

By default, the JSON field `reference_labels` is `density-material-button-v1`
and `updated_data` is `true`. With `--original-labels` the report records
`as-stored`, which reflects the supplied files.
See [original/corrected label migration and restoration](../VLABenchAgentInterface/README.md#original-and-corrected-scoring-labels)
for reversible on-disk updates. These tests measure non-interactive planning,
not simulator execution success.

## Future Stage 2 RL runs

The default Stage 2 parameter policy is `auto`: new runs use `freeze_inactive`,
which trains the shared LoRA adapter and active head while freezing the other
head. Intrinsically frozen base-model parameters remain frozen. Exact Stage 2
resumes preserve their recorded policy; legacy checkpoints without that field
retain the historical `freeze_shared` interpretation. Explicit `freeze_shared`
is still available for ablations. Policy changes require a new Stage 2 run
from a Stage 1 checkpoint.

For RL-only training without DFA or CE/BC anchors, use
[`utils/launch_rl_only_nodfa.sh`](utils/launch_rl_only_nodfa.sh). Set
`CUDA_VISIBLE_DEVICES` to a free GPU UUID, plus `STAGE1_CHECKPOINT`,
`PLANNING_DIR`, `CONTROL_SOURCE`, and a new `OUTPUT_DIR`, then execute it inside
the training environment. It enables fixed-seed unassisted evaluation before
training and after each epoch. Existing dataset-lineage guards still apply;
historical evaluation-exposed checkpoints cannot initialize a clean run.

Each domain logs shared trainable/optimizer parameter counts, gradient norms
and sampled weight deltas; epoch/progress checkpoints aggregate this in
`planner_evidence` and record `stage2_parameter_policy`. These diagnostics
show whether shared parameters actually receive updates. They do not certify
that the policy improved. Best-checkpoint selection requires fixed-seed
evaluation and the existing success/coverage/IK/retention gates; disabling
evaluation produces diagnostic epoch snapshots only. Rejection reasons are
saved explicitly, and a failed preflight stops before RL training.

## Controlled shortcut pilot

`python -m test_regr.JointEmbodiedAgentInterface.utils.leakage_pilot` prepares an
immutable manifest from `--planning-dir`, `--checkpoint`, `--source-root`,
`--archive-predictions`, and a new `--output` directory. It freezes the seed-42
split, selects 90 test episodes balanced across tasks and repeated/novel text
inputs, hashes scene files and decoded images, and freezes density references
before any input perturbation. This audits a historical checkpoint; it does not
train or certify an untouched official benchmark.

Evaluate each manifest using `eval_planning --split test --knowledge grammar
--no-dfa --pilot-manifest <manifest.json> --pilot-condition <condition> --output
<report.json> --decision-trace <decisions.jsonl>` plus the checkpoint's compatible
model and controller options. Conditions are `original`, `anonymous-objects`,
`no-images`, `shuffled-images`, `shuffled-instructions`, and
`anonymous-no-images`. The original condition must reproduce the archived
predictions and scores before interpreting the other conditions.

The pilot records actual prompt/chat text, input hashes, donor identities,
predictions and frozen-reference scores. Anonymization changes only the object
inventory and object-specific button hints in the prompt; instruction text,
canonical entity tables and scoring pointers remain intact. Donor instructions
must differ, and image views always come from one donor. Resume settings reject
changed checkpoints, manifests, sources and probe configurations. Interrupted
conditions rerun from the beginning; outputs use separate condition directories.
Report pilot scores separately from the full test. Changes under an input
ablation measure sensitivity and can include distribution shift.

## Source code map

All Python source files in the main folder are listed below. Task knowledge
and its activation/provenance are documented in
[Joint logical constraints](docs/JointLogicalConstraints.md).

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;"><colgroup><col style="width: 27%;"><col style="width: 73%;"></colgroup><thead><tr><th style="text-align: left; padding: 0.5em;">File</th><th style="text-align: left; padding: 0.5em;">Functionality</th></tr></thead><tbody>
<tr><td style="vertical-align: top; padding: 0.5em;"><a href="__init__.py"><code>__init__.py</code></a></td><td style="padding: 0.5em;">Exposes the joint graph builder, runtime, planner and training programs.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em;"><a href="world_graph.py"><code>world_graph.py</code></a></td><td style="padding: 0.5em;">Declares the three shared semantic parents and composes the authoritative EAI/VLABench domain graphs; preserves former runtime imports.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em;"><a href="models.py"><code>models.py</code></a></td><td style="padding: 0.5em;">Implements the shared vision-language planner and domain adapters, using the common observation contract and bound constraint policies.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em;"><a href="program.py"><code>program.py</code></a></td><td style="padding: 0.5em;">Runs supervised and reinforcement updates, allowed-mass and primal-dual losses, and domain-local rewards with scoped activation.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em;"><a href="checkpoint.py"><code>checkpoint.py</code></a></td><td style="padding: 0.5em;">Saves/restores joint state and compatibility metadata; records and checks separate logical-knowledge provenance.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em;"><a href="main.py"><code>main.py</code></a></td><td style="padding: 0.5em;">Builds data/models/runtime and controls training stages, evaluation, retention gates and checkpoints.</td></tr>
<tr><td style="vertical-align: top; padding: 0.5em;"><a href="eval_planning.py"><code>eval_planning.py</code></a></td><td style="padding: 0.5em;">Evaluates planning and knowledge/observation ablations; reports the current manifest and checkpoint knowledge provenance.</td></tr>
</tbody></table>

Knowledge/runtime support lives in `utils/`:

- [generation_runtime.py](utils/generation_runtime.py): compilation, contextual binding and activation scopes.
- [planner_context.py](utils/planner_context.py): the shared observation-field contract and precedence rules.
- [knowledge_manifest.py](utils/knowledge_manifest.py): inspectable formula/ontology/source fingerprints and compatibility validation.
- [world_schema.py](utils/world_schema.py): the existing schema/vocabulary checksums.
