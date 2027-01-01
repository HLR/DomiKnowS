# Reading the Büchi and HMM generation replay

Run this command from the RelationalGraph root in the project environment.

```powershell
python -m Tasks.buchi_hmm_comparison.run_demo --visualize test_regr/runs/buchi_view/comparison.html
```

Open the printed file link. The exported HTML works offline and contains
the trained models' recorded decisions. The source template `viewer.html`
needs the exported data. Re-run the command after changing the demo.

## Two decisions to inspect

1. **Greedy, step 5.** The Büchi panel has emitted `AAAA` and still needs
   a C. The HMM panel has emitted `ACAC` and already satisfies that rule.
   Neither can end with B because the supplied tail starts with A. Compare
   the last column in both panels. Only C survives on the left. A and C
   survive on the right.
2. **Sample, seed 2, steps 1 and 2.** Both heads start with B in the
   example run. Watch the B counter advance and the follow-up rule enter
   **C next**. On the next step the Büchi head already requires C, while
   the HMM assigns probability to other symbols until the decoder applies
   the DFA. Both finish that decision with 100% on C.

Select a run, click a step number, use the arrow keys or press Play.
The controls advance both panels together. A highlighted token is the
decision made on that step. Earlier tokens form the prefix used for scoring.
Greedy and 16 paired sampling runs share the same five-symbol budget.
Sampling results may vary across Torch versions.

## Probability columns

All columns are normalized over the emittable task alphabet A, B and C.
The prompt, END, the catch-all label and the repeating tail are excluded.

| Column | Büchi head | Three-state HMM |
| --- | --- | --- |
| Before | Softmax of the learned label biases before automaton filtering | Predictive emission probabilities given the observed prefix |
| Head | Next-label distribution after native automaton filtering | Same as Before because the HMM has no native hard filter |
| After | Head probabilities conditioned on the joint legal choices | Head probabilities conditioned on the joint legal choices |

For example, if the head gives A, B and C probabilities of 0.6, 0.3 and
0.1 and only B is blocked, the decoder divides A and C by 0.7. The result
is approximately 85.7%, 0% and 14.3%. Greedy selects the largest remaining
probability. Sampling draws from the full final distribution.

## Product automata

The two product maps sit below the token probabilities. They retain the
individual rule states so that a transition can be traced back to the
constraint diagrams below. Only reachable states with a possible accepting
continuation appear. The first state is P0 or Q0. IDs are local to each map.

The pale source and filled destination mark one generation step. On a
self-loop they coincide. A highlighted arrow shows the emitted symbol.
Percentages on outgoing arrows give its alternatives under the current
prefix and remaining budget. A dashed edge marked × is structurally possible
but blocked at this step. A double border allows stopping with the supplied
tail. This is separate from the recurring-state test on the Büchi diagram.

**Büchi product.** Each P node stores the native state, the number of Bs
and whether C has appeared. There are seven productive combinations.
The native state already tracks whether B needs a C. The table shows
the result of each possible next symbol. A rejected transition has no
productive destination. A named destination with zero probability can
still be unreachable within the available steps.

**HMM product.** Each Q group stores the B count, C presence and pending
obligation. Crossing the five groups with S0, S1 and S2 gives 15 product
states. A token fixes the next constraint group, while uncertainty over
the hidden state remains. The highlighted group edge aggregates nine
hidden transitions. The matrix expands that edge, with the source hidden
state in each row and the next hidden state in each column.

For chosen symbol x, each cell is the constrained probability of x times
the posterior probability of the source state given x times the learned
transition probability. The matrix sums to the probability of choosing x,
up to rounding. The lower HMM diagram conditions on x already being chosen,
so its nine flows sum to one. The highlighted matrix cell carries the most
joint mass. It does not imply a single observed hidden path.

Choose **Expand** below the matrix to see all nine arrows between the
active groups. Node percentages sum the outgoing or incoming joint mass
for the selected token. The expanded view stays open as you advance.

## Constraint diagrams

Read each diagram from its start arrow. The highlighted edge consumes the
selected symbol. Its destination is filled. A double circle marks a state
where the rule would accept if generation stopped. The × sink rejects all
continuations. A loop leaves the state unchanged.

| Rule | State update | Consequence for generation |
| --- | --- | --- |
| At most one B | The first B moves from 0 B to 1 B | Another B reaches the sink |
| At least one C | A C moves from No C to C ✓ | The last slot must be C if none has appeared |
| B must lead to C | B moves from Free to C next | Only C clears the obligation. A final B would conflict with the tail |

The letter badges describe choices **before** the selected symbol is
consumed. A crossed-out letter cannot complete that rule within the
remaining budget. The colored edge and filled state show what happened
**after** selection. The joint choices come from the decoder's product
automaton, which checks that the same continuation satisfies all rules.
The individual masks agree with the product on these recorded prefixes.
That agreement need not hold for arbitrary combinations of DFAs.

The first two DFAs come from the DomiKnowS graph. The HMM uses the third
DFA directly. On the Büchi side the third diagram summarizes the equivalent
finite obligation under the fixed `AC` tail. The native Büchi automaton
also requires infinitely many visits to Seen C. The tail provides those
visits without counting toward the five-symbol requirement.

## Model diagrams

**Büchi.** The highlighted edge shows the transition taken. Percentages on
the source's outgoing edges are the final token probabilities. They belong
to the generation head and decoder. The automaton itself is deterministic
in this example.

**HMM.** The table shows the prior, the likelihood of emitting the chosen
token in each hidden state, and the posterior. Multiply the prior by the
likelihood and normalize to get the posterior. The emission row is a
likelihood for each state and need not sum to one across states.

Each line carries the source posterior times the learned transition
probability. Incoming flows sum to the next prior. Switch **Flow mass**
to **Transition probability** to inspect the learned weights. Width still
encodes flow. Hover for the calculation. The last step projects a next
prior without generating a sixth token.

## Verification

The exporter compares legal choices against exhaustive enumeration of all
243 words, checks the fixed-tail projection against the Büchi head and
checks the probability of each selected token against its decoder score.
Run the focused tests with the following command.

```powershell
python -m pytest -q test_regr/generation/test_buchi_hmm_comparison.py
```
