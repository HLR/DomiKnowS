# Horizonless versus bounded lookahead

**No change in task success.** Both horizonless methods lost one EAI policy acceptance in each mode on the same task. Every VLABench prediction matched bounded decoding. The standalone and joint results were identical episode by episode.

| Domain | Runtime | Method | Task successes | Policy accepted | Raw accepted | Verified fallback | Changed vs bounded |
|---|---|---|---:|---:|---:|---:|---:|
| EAI | Standalone | Immediate | 123/438 (28.08%) | 127 | 0 | 127 | 1 |
| EAI | Standalone | Bounded (8) | 123/438 (28.08%) | 128 | 1 | 127 | 0 |
| EAI | Standalone | Horizonless | 123/438 (28.08%) | 127 | 0 | 127 | 1 |
| EAI | Standalone | Nested horizonless | 123/438 (28.08%) | 127 | 0 | 127 | 1 |
| EAI | Joint | Immediate | 123/438 (28.08%) | 127 | 0 | 127 | 1 |
| EAI | Joint | Bounded (8) | 123/438 (28.08%) | 128 | 1 | 127 | 0 |
| EAI | Joint | Horizonless | 123/438 (28.08%) | 127 | 0 | 127 | 1 |
| EAI | Joint | Nested horizonless | 123/438 (28.08%) | 127 | 0 | 127 | 1 |
| VLABench | Standalone | Immediate | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |
| VLABench | Standalone | Bounded (8) | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |
| VLABench | Standalone | Horizonless | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |
| VLABench | Standalone | Nested horizonless | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |
| VLABench | Joint | Immediate | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |
| VLABench | Joint | Bounded (8) | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |
| VLABench | Joint | Horizonless | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |
| VLABench | Joint | Nested horizonless | 1,353/4,500 (30.07%) | 4,196 | 4,196 | 0 | 0 |

## Interpretation

- **EAI** — All 123 successes came from the existing verified goal fallback. No raw HMM prediction satisfied the goal. Three final plans exactly matched their references per method and mode. Success from the fallback cannot be attributed to lookahead.
- **Regression** — On `packing_bags_or_suitcase_0_Merom_1_int_0_2021-10-26_10-04-07`, bounded decoding emitted labels `[6, 292, 0]` and the policy accepted it. The two horizonless variants and immediate scoring repeated `[6, 292]` three times and hit the repeat guard. The bounded plan also failed the task goal. The change is −1/438 (−0.23 percentage points) in acceptance, with no change in success.
- **VLABench** — Strict match was 30.07%, graph PM was 31.76%, and acceptance was 93.24%. The same 304 dead ends occurred for all methods. There were 100 each in `book_rearrange`, `take_chemistry_experiment`, and `texas_holdem`, plus four in `hammer_nail_and_hang_picture`.
- **Recommendation** — Keep bounded decoding as the default. The unbounded calculation improves completion probabilities, but these runs provide no measured task benefit. The small HMM is weakly conditioned and the two grammars do not require deep nesting. A matched instruction-conditioned planner comparison and a deeply nested task would address those limitations.

[Paired counts and differences](comparison.json) · [Independent verification](validate-final.log) · [84 passing tests](full-suite.log)

[Standalone EAI](standalone-eai.jsonl) · [Joint EAI](joint-eai.jsonl) · [Standalone VLABench](standalone-vlabench.jsonl) · [Joint VLABench](joint-vlabench.jsonl)

## What the experiment measures

Each standalone and joint episode uses its own benchmark-compatible DomiKnowS policy. The experiment generated 39,504 plans across 9,876 episode-mode pairs and four decoding methods. All methods use the same fixed type-emitting HMM per split and the same hard policy. There is no neural planner, camera inference, simulator execution, or safety-integrated evaluation in these numbers. The joint setting builds the shared world graph and runtime. It does not pool HMM training data across domains.

The EAI HMM uses five deterministic folds by dataset index modulo five. Each example is scored using counts estimated on the other four folds of the 438 examples. The shared vocabulary and syntax are defined for the whole split. These are row-level folds and may share task families. VLABench uses 110 independently generated training examples with disjoint episode IDs. Initial, transition and within-type emission counts have additive smoothing of 0.1. Hidden states represent token classes, including action arity, argument and end-of-plan. Each token has nonzero emission probability in only one class. The exact post-observation belief is therefore the corresponding row of the HMM transition matrix.

Greedy decoding ranks legal next labels by HMM mass multiplied by the probability of valid completion. The immediate baseline uses mass alone. The bounded baseline uses the existing `HMMDFAStaticLookahead` with at most eight future tokens. The two horizonless variants use eventual completion probabilities. All three future scorers use a common finite action syntax projection. The nested form pushes an entity requirement and discharges it when the object arrives. Optional second EAI objects remain internal. Every proposed transition is checked with the episode policy and EOS requires acceptance. This experiment uses immediate semantic checks, so a legal prefix can still lead to a dead end. It does not sum over all future world states.

The output caps were 135 EAI tokens and 61 VLABench tokens. For EAI, repeating the same token pair three consecutive times terminates the greedy attempt. After any failed EAI attempt, the existing goal guide may supply a verified plan from the initial state. We check that plan against both the grammar and episode policy. The JSONL records retain both predictions. Failed attempts count against the full denominator. No reference plan is supplied to the decoder as a fallback.

EAI success requires an accepted plan and a passing `evaluate_goal_satisfaction` result for the task goal. VLABench success is an accepted plan with an exact ordered match after grounding entity pointers. PM is the mean graph precise-match score over all examples, counting rejected plans as zero. Neither measure establishes physical success.

## Probability checks

An independent dense linear system on each small scoring grammar checked the sparse result and the nested summary. The bounded implementation was checked against eight explicit matrix updates. Across five EAI folds, the probability of generating a syntactically complete plan from the initial belief was 0.2695–0.2785 within eight tokens and about 0.9983 with no cutoff. On VLABench these values were 0.8652 and 0.9883. These probabilities describe syntactic completion under the HMM.

The final verification also compared the complete candidate ranking against the independent solve at every projected control state for the prior and every possible post-observation belief. All horizonless rankings matched. The maximum absolute error against the direct infinite solve was below 1.01e-10 for the finite solver and 3.5e-15 for the nested solver. The flat benchmark grammars have at most one pending entity. The direct solve checks that this stack is determined by the control state, so both infinite methods should agree. Deeper, mismatched and top-dependent returns are tested separately.

## Reproduction

Run from the repository root with the project environment. Use the same CPU settings for comparable runs.

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
New-Item -ItemType Directory -Force lookahead-output
foreach ($mode in "standalone","joint") {
    foreach ($domain in "eai","vlabench") {
        python -m test_regr.JointEmbodiedAgentInterface.utils.benchmark_lookahead $mode $domain "lookahead-output/$mode-$domain.jsonl"
    }
}
python -m test_regr.JointEmbodiedAgentInterface.utils.validate_lookahead
python -m test_regr.JointEmbodiedAgentInterface.utils.compare_lookahead lookahead-output/standalone-eai.jsonl lookahead-output/joint-eai.jsonl lookahead-output/standalone-vlabench.jsonl lookahead-output/joint-vlabench.jsonl
```
