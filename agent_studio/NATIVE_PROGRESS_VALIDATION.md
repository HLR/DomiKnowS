# Native planner validation after the decoding changes

On 23 December 2026 Chrome drove the Studio training, experiments and inference views. The scheduler selected H100 NVL cards on gpu2 through SSH and Docker with the existing Python virtual environment. Each job requested an automatic GPU with at least 52,000 MiB free. No utilization override was needed. Each fresh inference worker loaded the checkpoint from its corresponding training run.

[Machine-readable results](native_progress_results.json) include full job IDs, log paths, source snapshot hashes, optimizer counts, selected labels and per-step decisions. In Studio, search Experiments by the eight-character run prefix below. On gpu2, the log path is `~/.agent-studio/jobs/<full job ID>/log`.

## Reference replay

Both standalone and joint benchmark-compatible policies produced identical verdicts by ID. EAI accepted 427 of 438 references, with the same 11 goal failures as before. VLABench accepted 4,500 of 4,500 references. All IDs were unique within each run. These figures measure reference acceptance, independent of inference quality.

## Native GPU results

| Training | Run | Physical GPU | Container PID | Optimizer updates |
|---|---|---:|---:|---:|
| Standalone BEHAVIOR | 043aa9a0 | 0 | 40313 | 4 |
| Standalone VirtualHome | 61f628fe | 2 | 40676 | 4 |
| Standalone VLABench | 6fddf929 | 0 | 38458 | 8 |
| Joint planner and controller | e8cf9a25 | 1 | 40458 | 3 planner and 3 controller |

Each optimizer step had gradients on CUDA parameters. The backbone was Qwen3-VL-8B-Instruct. Joint training also used the SigLIP base patch16-224 vision encoder. I used a 0.15 auxiliary margin weight for these runs, two VLABench SFT epochs and three alternating joint rounds. The EAI runs used one epoch. The joint split used 13 EAI and 10 VLABench examples, consistent with the earlier successful joint smoke test. These are small integration runs.

| Inference | Run | Physical GPU | Container PID | Before | Final |
|---|---|---:|---:|---|---|
| Standalone mopping | 4e03b666 | 0 | 47925 | Search exhausted | Goal met in 17 tokens |
| Standalone collecting cans | 65185e47 | 1 | 48061 | Search exhausted | Goal met in 25 tokens |
| Standalone floor lamp | 1f050c80 | 2 | 48284 | 63 tokens | Goal met in 11 tokens |
| Joint modem | fada2b62 | 5 | 48450 | 135 tokens | Goal met in 7 tokens |
| Joint ketchup | fada2b62 | 5 | 48450 | Wrong object and receiver | Strict match |
| Standalone BBQ sauce | 409fde47 | 3 | 48987 | Wrong object | Strict match |

Token counts include EOS. The joint worker evaluated both heads. All four EAI predictions met their symbolic goals, with different sequences from the demonstrations. The can collection diagnostic uses a training example. The floor lamp plan still walks to the bathroom before turning toward the lamp. The joint modem plan switches the modem on before grasping it. Physical feasibility has not been validated.

The VLABench standalone example came from the official corpus and the joint example from the independent training corpus's validation split. The standalone model preferred sugar among the legal choices. The instruction cue favored BBQ sauce. Joint grounding narrowed ketchup and the pan to one allowed pair. These results measure the composed decoder. They cannot isolate the effect of training or establish full benchmark accuracy.

## Implementation and regression checks

1. [Completion proposals](../domiknows/embodiedAgent/completion.py) use grounded literals and typed universal goals. Each proposed suffix must pass the bound automaton and EOS check. The original search remains available when the proposal fails. The 10,000 expansion limit is unchanged.
2. [Physical checks](../domiknows/embodiedAgent/guidance.py) use explicit hand, placement and distance observations. A hand may acknowledge its own placement once. A missing observation remains unknown. The safety wrapper rechecks proposals through its own transition function.
3. Deterministic ranking replays a previous action and argument in the current state before discouraging a redundant choice. Valid repetitions with different objects remain available. Stochastic sampling retains its original distribution.
4. The named-object condiment adapter intersects observed candidates with allowed roles, grounds unambiguous instructions and uses language clues as preferences. It uses no evaluation labels. The adapter does not provide general visual recognition.
5. Studio's native CLI array accepts `"--progress-margin", "0.15"`. The optional training term separates the demonstrated label from the strongest competitor. The default weight is zero. Decision events show the best legal model label before guidance, the selected label, legal count, preference and logit difference.
6. The expanded benchmark regression run passed 235 tests. A separate framework and guidance run passed 36 tests, including a safety-wrapper counterexample. An earlier run including Studio passed 214 tests with 293 warnings. The suites overlap. All five UI tests passed.

Reference replay is available through `python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay MODE OUTPUT.jsonl --domain DOMAIN` with MODE set to standalone or joint and DOMAIN set to eai or vlabench. These checks require the benchmark datasets. The BEHAVIOR mask regression uses the benchmark policy context, including input-derived semantic action permissions and the initial scene key.

