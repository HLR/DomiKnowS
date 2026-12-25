# Horizonless HMM lookahead

The implementation follows [Horizonless Lookahead for Language Model Control under Nested Constraints](https://yidouweng.github.io/assets/pdf/horizonless_lookahead.pdf). It assumes a fixed, row-stochastic HMM with emission before transition. Prefix-dependent HMM parameters cannot be summarized once.

## Decoder

```python
results = controller.decode_hmm_dfa(
    prompt_ids, search="beam", beam_size=4, max_new_tokens=128,
    lookahead_backend="horizonless",
    convergence_tolerance=1e-10, max_iterations=10000,
)
```

The default remains `bounded`. The output cap, hard token mask and stopping rules still apply. The horizonless score estimates the probability of eventual valid termination without truncating the future to the remaining output budget. A timeout, external callback or cap can still interrupt generation. Use a valid EOS edge into an accepting state. A nonzero lookahead weight adds log completion probability to the base score.

For a bound predicate monitor, `horizonless_grammar` explicitly scores only the finite context-conditioned grammar. The full episode monitor checks legality during generation. This projection can assign positive mass to a grammatically valid but semantically impossible suffix. Use `--hmm-lookahead-backend horizonless_grammar` in the EAI settings evaluator. The VLABench native grammar generator accepts `lookahead_backend="horizonless"` for its serialized action table. The action inventory must have unambiguous, probability-preserving continue and stop serializations.

## Finite and action solvers

For finite control state q and hidden state h, the vector of completion probabilities satisfies

```text
x[q] = finish[q] + sum_j emission_mass[q,j] * (A @ x[j])
```

The product is evaluated using grouped source/destination edges. No dense square product matrix is needed. The storage cost is proportional to the number of hidden states times the number of states and grouped edges, plus the HMM. The action variant sums token-trie operators per group. Both iterate from lower and upper bounds, excluding states with no positive-probability path to termination. A gap above tolerance at the iteration limit raises `ConvergenceError`. Result metadata includes the selected backend, iteration count and truncation bound. Bounds describe truncation in exact arithmetic and exclude floating-point roundoff.

## Nested constraints

```python
from domiknows.generation import NestedConstraint

nested = NestedConstraint(
    calls={"(": "round", "[": "square"},
    returns={")": "round", "]": "square"},
).compile(dfa, vocabulary.eos_label, vocabulary)
# Use nested as the controller's dfa and select the horizonless backend.
```

Calls push a symbol and returns must match the top. EOS requires an empty stack. Optional `return_states` restricts the control states where the return token pops. For more general nested-word automata use `NestedAutomaton.from_transitions(internal_dfa, eos, calls=..., returns=...)`. Its call table maps (state, label) to (destination, pushed symbol) and its return table maps (state, label, top) to destination. Internal, call and return labels are disjoint. The base DFA supplies EOS and accepting states. Hard reachability uses shortest balanced paths and the cost of discharging the pending stack.

With joint-state matrices for internal tokens, calls and returns, the balanced path sum is computed from zero using

```text
W = I + T W + sum_s C[s] W R[s] W
beta[empty] = W end
beta[stack + s] = W R[s] beta[stack]
```

The cache reuses a predecessor when the stack pops. The balanced summary is a path sum and can exceed one. The solver bounds the omitted mass by the sum of pre-EOS survival probabilities starting at the iteration count. This requires almost-sure EOS under the HMM. The bound also covers a suffix with pending returns, since all accepting suffixes shorter than the iteration count are included. The dense implementation estimates memory before allocating and rejects summaries above 512 MiB. Runtime per round is cubic in the number of joint states with ordinary matrix multiplication. It supports deterministic nested-word constraints, without arbitrary epsilon moves or nondeterministic stack operations.
