# Reference replay and DFA verification

The run used the local Windows checkout on 24 December 2026, with HEAD at c88ace60 and working-tree changes included. The Python source hashes are in source_hashes.json. The reference replay used CPU only, one worker per mode and domain.

## Baselines

The before files are archived per-plan outputs from 23 December. EAI uses proof6-{mode}-eai.jsonl and VLABench uses phase-{mode}-vlabench.jsonl from the Windows temporary directory. They are the pre-change comparison, not a reconstruction from Git HEAD. The manifest hashes are checked as fields of the output. They do not independently establish identity of all source files or inputs.

## Replay

Run each combination of standalone and joint with eai and vlabench from the repository root. Replace the braces with the mode and domain.

```
.venv/Scripts/python.exe -u -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay {mode} replay_explicit_bindings_20261224/after-{mode}-{domain}.jsonl --domain {domain} --profile benchmark-compatible
.venv/Scripts/python.exe -m replay_explicit_bindings_20261224.provenance
.venv/Scripts/python.exe -m replay_explicit_bindings_20261224.compare
.venv/Scripts/python.exe -m replay_explicit_bindings_20261224.audit
```

The VLABench loader defaults to visual observations and corrected density labels. The EAI budget uses the longest reference. The comparison checks the full identifier set, mode, profile, rejection reason, token position, token when present, and policy digest. See summary.json, differences.json and rejections.json.

## Verification

The separate audit reads the 65 changed VLABench declarations and 26 operation, request and execution safety declarations from formulas.json. It adds the shared preservation rule with its predicate alias. It compares compiled syntax, free variables and 96 finite interpretations per declaration to a direct interpreter of the saved formulas. The final audit uses targeted negative and positive examples where random sampling missed rare antecedents. See truth-final.log and truth_checks.json. The earlier truth.log is exploratory.

The pytest inventory is recorded in collection.log. Test numbers here are zero-based. The first run completed through test 69 before its redundant continuation was stopped. Tests 0–67 also ran as base. Tests 68–69 are the first two bounded equivalence cases in compiler.log. Cases 70–73 and 89 ran as individual mask jobs, 74–88 as counterexamples, and 90 onward as more. Repeated tests are counted only once.

Acceptance means the benchmark policy accepted the supplied reference through EOS. It does not measure learned planning, simulation success or approval by the optional safety-integrated profile.

