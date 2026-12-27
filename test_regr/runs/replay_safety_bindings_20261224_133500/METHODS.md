# Safety-integrated replay methods

The runner was test_regr.JointEmbodiedAgentInterface.utils.framework_replay on the local Windows checkout, with CPU workers, no evaluation limit and the safety-integrated profile. OMP_NUM_THREADS and MKL_NUM_THREADS were 1. CUDA_VISIBLE_DEVICES was empty. EAI used the longest reference budget and the cached BEHAVIOR and VirtualHome sets. VLABench used default visual observations and corrected density labels. The runner was given no optional VirtualHome reconstruction or command overrides.

## Baselines

- The historical comparison uses the full ea-lifestandalone.jsonl and ea-lifejoint.jsonl files archived in the temporary directory on December 22. Copies are included as archive-standalone.jsonl and archive-joint.jsonl. These runs precede the relation edits and omit detailed status and missing-evidence fields introduced later.
- The controlled comparison runs both schemas under the same current runner, evidence and configuration. No clean pre-edit checkout existed. The isolated previous directory contains reconstructed Python module versions. Six files came from c88ace60. For complex_lcs.py the reconstruction preserves the existing shared milestone helpers. For the untracked safety.py it reverses only the relation argument edits. The module finder in baseline.py selects those files only for the before processes. The log records each imported replacement. The hashes in before_after_sources.json list the prior and current versions in order. All other code is shared, so this measures the binding change separately from other differences since December 22.
- The earlier benchmark-compatible run provides an additional check of each plan’s original DFA verdict. The safety profile can admit a plan with unresolved observations. Only the passed category denotes that all checks recorded for the plan passed. No checks means the runner recorded no safety checks. Violations and domain rejections are separate outcomes. These results concern supplied plans, not simulator execution.

## Reproduction

Run from the repository root with the local virtual environment. For each combination of MODE (standalone or joint) and DOMAIN (eai or vlabench), substitute the actual values. The previous modules are already saved. Rebuilding them with baseline prepare requires the same working tree and commit.

```
python -u -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay MODE replay_safety_bindings_20261224_133500/after-MODE-DOMAIN.jsonl --domain DOMAIN --profile safety-integrated
python -u -m replay_safety_bindings_20261224_133500.baseline MODE replay_safety_bindings_20261224_133500/before-MODE-DOMAIN.jsonl --domain DOMAIN --profile safety-integrated
python -m replay_safety_bindings_20261224_133500.compare
```

The comparison validates counts, unique identifiers, profiles and modes, then joins records by task or episode identifier. It checks full record equality and file hashes in the controlled comparison. For the archive comparison it reports changes in the common fields, including pending rules, violation details and acceptance. The sibling replay_explicit_bindings_20261224 directory supplies the benchmark-compatible outputs and EAI split mapping.

