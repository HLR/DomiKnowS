# Full Joint rule revision run

Use the standard Joint `train-agent --two-stage` command. The frozen and adaptive arms start from the same five-epoch supervised checkpoint and 20,000-step controller warmup for each seed. Both arms run three reinforcement-learning epochs. The model, fixed action vocabulary, optimizer inputs, task distribution, and development and final episode identities are shared. Frozen keeps version zero. Adaptive can publish one Policy Certainty-ranked action-rule revision per domain after each completed Stage 2 epoch.

```mermaid
flowchart LR
    I["Frozen episode and evidence manifest"] --> W["Joint supervised training and controller warmup"]
    W --> F["Frozen Stage 2 · EAI v0 and VLABench v0"]
    W --> A["Adaptive Stage 2 · one pinned snapshot per episode"]
    D["Independent discovery and validation receipts"] --> R["Policy Certainty and adapter regression"]
    A -->|Epoch completed| R
    R -->|Passing revision| A
    F --> E["Paired final EAI and VLABench evaluation"]
    A --> E
```

## Freeze the inputs

Create a `joint-rule-revision-v1` JSON manifest before training. Keep the manifest, its observation receipts, and the datasets together with their collection provenance. Resolve receipt paths relative to the manifest.

| Manifest field | Contents |
| --- | --- |
| `datasets.eai.{optimizer,development,final}` | Ordered entries with `id`, `group` and `identity`. Use the zero-based dataset indices and fingerprints from `eai_identities(examples)`. Keep the complete canonical ordered validation cohort in final. Add a separate BEHAVIOR/iGibson final cohort from outside optimizer and development. |
| `datasets.vlabench.{optimizer,development,final}` | Episode IDs, scene groups, and metadata fingerprints from `vlabench_identity(example)`. Prepare an independently labeled optimizer/development corpus and a separate final planning corpus. Episode and scene groups are disjoint across splits. |
| `evidence.{eai,vlabench}.{discovery,validation}` | Lists of `{"path":"receipt.json","sha256":"…"}` entries. Use disjoint observed episodes and scene groups for discovery and validation. Supply initial evidence for articulation, grasp, and placement in both domains. |
| `native_rollouts.{optimizer,development,final}` | Lists of `{"task":"…","seed":42,"episode_id":"…"}` entries. Include all configured primitive tasks. Final requires at least 20 distinct simulator seeds per task. Use distinct episode IDs and task-seed pairs across splits. |

Each receipt has `source` (`native-simulator` or `independent-replay`), `provenance`, and `transitions`. Record the simulator or replay version, collection method, and observations used to assign outcomes in provenance. Each transition contains `episode_id`, `group`, `step_id`, `task`, `family` (`articulation`, `grasp`, or `placement`), `action`, `arguments`, signed `before` and `after` fact lists, and `outcome`. Signed lists use `{"positive":[["open","fridge"]],"negative":[["locked","fridge"]]}`. Missing facts stay unknown.

Use `applied` for executed actions with observed outcomes. Set `confirmed_precondition:true` only when the evidence establishes the symbolic rejection. Record controller or simulator failures separately. Include the native action and argument bindings as `native_action` and `native_arguments` when they differ from the rule action. For example, a VLABench `place:held(apple,bowl)` rule binds the held object and destination while native `place` receives the destination pointer. The optional `context.planning_facts` carries measured holdings and capabilities for reproducing adapter checks. `available_epoch` releases later discovery evidence at the specified zero-based Stage 2 epoch. The held-out validation set stays fixed.

Record `simulator_seed` for VLABench transition measurements. Their task-seed pairs and episode IDs must be disjoint from the matched native rollout splits.

Expert planning labels, EAI gold action sequences, and terminal-only rewards cannot serve as transition measurements. The manifest freezes independently collected evidence. An application-supplied VLABench environment can expose `read_rule_revision_facts(observation=..., entities=...)` to supply current planning facts during rollout. The rollout also uses the native held-object observation when it identifies the entity. Train-side rollout outcomes are reported separately from the evidence receipts.

To calibrate Policy Certainty, include `certainty_labels` in the discovery and validation receipts. Each label has `episode_id`, `group`, `case_id`, `rule_id`, `version`, `definition_id` and `supported` (`true`, `false` or `null` for unknown). Generate the exact definition ID with `engine.certainty_definition_id(CertaintyTarget("rule", rule_id), snapshot=snapshot)`. Use observed cases with independent labels. An active version consumes only its own labels. If calibration changes a conflict winner, the engine also checks the held-out transitions and adapter replay.

### Collect independent transition receipts

For VirtualHome, put upstream script IDs and their scene groups in a JSON array such as `[{"id":"1004_2","group":"virtualhome-scene-1"}]`. An optional `commands` array supplies an alternative action sequence to replay on the same initial graph. Give alternate sequences distinct `trial` names and disjoint `step_offset` values. They keep the source episode ID so evidence from the same scene instance only counts once per measure. Use the official `eai-eval` package and its `programs_processed_precond_nograb_morepreconds` directory. Cases from the same scene group belong in the same split.

```bash
python -m test_regr.JointEmbodiedAgentInterface.utils.export_virtualhome_receipts \
  --dataset "$VIRTUALHOME_DATA" --cases "$VH_CASES" --output "$VH_RECEIPT"
```

For BEHAVIOR, use the official EAI environment with iGibson and its assets. Each case supplies its `id` (the upstream demo name), `group`, and an `actions` array such as `[{"action":"OPEN","object":"cabinet_1"}]` using names from that demo. The exporter uses the upstream evaluator's evolving graph.

```bash
python -m test_regr.JointEmbodiedAgentInterface.utils.export_behavior_receipts \
  --cases "$BEHAVIOR_CASES" --output "$BEHAVIOR_RECEIPT"
```

For VLABench, use separate acquisition seeds for discovery and validation. The measured expert collector can produce one `rule_revision.json` per episode next to the scene snapshot and operation record. An execution or sensor failure does not establish a symbolic rejection.

```bash
python -m test_regr.VLABenchAgentInterface.research.collection \
  --output "$VLABENCH_EVIDENCE" --rule-revision-only \
  --seed-base 4701000 --tasks select_fruit insert_flower cool_drink
```

Receipt-only collection skips recording camera frames for controller training. Use `--rule-revision-receipts` to capture both artifacts. The EAI export commands print the receipt SHA-256. Add the VLABench receipt checksums from the collection directory's `data_hashes.json`. Review the receipts for scene overlap and mode coverage before adding them to the Joint manifest.

## Preflight and launch

`python -m test_regr.JointEmbodiedAgentInterface.utils.freeze_run_inputs --help` describes the input freezer used for the seed-42 campaign. It reads the released EAI Parquet splits and the two VLABench planning roots, copies and verifies the evidence receipts, and writes the manifest. EAI keeps the canonical 88 VirtualHome cases, groups sibling program variants together, and reserves complete BEHAVIOR scene families. VirtualHome program variants share the benchmark's base apartment layout. Native VLABench final evaluation uses 20 seeds for every configured primitive task. The separate official planning comparison samples up to 20 independent scenes per available task.

Run these commands from the candidate checkout in a GPU environment with the planner model, official simulator, and controller data installed. Set `MANIFEST`, `VLA_TRAIN`, `VLA_FINAL`, `VLA_CONTROL`, `QWEN`, `RUN_ROOT`, and the physical GPU for the process. Reuse the same source revision and input artifacts for both arms.

```bash
common=(
  --two-stage --task all --execution-assistance off
  --stage1-epochs 5 --controller-warmup-steps 20000 --stage2-epochs 3
  --stage2-retention-policy continue --rule-revision-manifest "$MANIFEST"
  --rule-revision-require-full --planner-model "$QWEN"
  --vlabench-planning-dir "$VLA_TRAIN" --control-source "$VLA_CONTROL"
  --device cuda
)
set -e
set -o pipefail
python -m test_regr.JointEmbodiedAgentInterface.main train-agent "${common[@]}" \
  --rule-revision frozen --rule-revision-preflight \
  --rule-revision-final-planning-dir "$VLA_FINAL" --output "$RUN_ROOT/preflight"

seed=42
run="$RUN_ROOT/seed-$seed"
mkdir -p "$run"/{warmup,frozen,adaptive}
python -m test_regr.JointEmbodiedAgentInterface.main train-agent "${common[@]}" \
  --seed "$seed" --rule-revision frozen --stop-after-controller-warmup \
  --output "$run/warmup" 2>&1 | tee "$run/warmup/train.log"
for mode in frozen adaptive; do
  python -m test_regr.JointEmbodiedAgentInterface.main train-agent "${common[@]}" \
    --seed "$seed" --rule-revision "$mode" --output "$run/$mode" \
    --resume "$run/warmup/joint_controller_warmup.pt" 2>&1 | tee "$run/$mode/train.log"
  python -m test_regr.JointEmbodiedAgentInterface.main train-agent "${common[@]}" \
    --seed "$seed" --rule-revision "$mode" --output "$run/$mode" \
    --resume "$run/$mode/joint_stage2_epoch_002.pt" --rule-revision-final-eval \
    --rule-revision-final-planning-dir "$VLA_FINAL" 2>&1 | tee "$run/$mode/final.log"
done
python -m test_regr.JointEmbodiedAgentInterface.utils.rule_revision \
  "$run/frozen/rule_revision_final.json" "$run/adaptive/rule_revision_final.json" \
  > "$run/paired.json"
```

Complete the matched seed-42 run before extending the comparison to seeds 43 and 44. Report EAI goal success against the original SimpleTL goal and a fixed execution oracle, with VirtualHome and BEHAVIOR/iGibson broken out. Report unassisted native VLABench completion by task and seed. Review retention flags when interpreting final-epoch metrics. Inspect `rule_revision/eai-revision.jsonl` and `rule_revision/vlabench-revision.jsonl` alongside the checkpoint's restored version history. Keep physical GPU, PID, stage and log path with the run record.

`rule_revision_final.json` contains a `paired_snapshots` comparison within each checkpoint. EAI and native VLABench run the same final cases under active and version-zero rules. When both snapshots are identical, final evaluation runs once and excludes the reused arm from timing comparisons. VLABench also retains its separate offline planning metrics. For an explicitly revised EAI task goal, the report stores the goal definition and scores both arms against it separately from the original goal.

The command that writes `paired.json` compares the two training checkpoints. It checks the shared manifest and warm-up identity, validates the declared cohorts, and compares native rollouts on matching task seeds. A revised goal contributes a paired win or loss only when both checkpoints were scored against the same goal definition.
