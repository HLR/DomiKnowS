# Generate the same stream with a Büchi head and an HMM

From the RelationalGraph root, run the following command using the project's Python environment.

```sh
python -m Tasks.buchi_hmm_comparison.run_demo
```

## Step-by-step visualization

See the [visualization guide](README_visualization.md) for a walkthrough
of the three constraint DFAs, the probability columns and the model graphs.
The [product maps](README_visualization.md#product-automata) show how the
model and rule states move together on each emitted symbol.

```sh
python -m Tasks.buchi_hmm_comparison.run_demo --visualize test_regr/runs/buchi_view/comparison.html
```

Open the printed file link in a browser. Choose greedy decoding or one
of 16 paired sampling seeds. Press Play or use the arrow keys to advance
both panels. The highlighted symbol is the current decision. Each bar
shows its probability after applying the constraints to that panel's prefix.
Watch for a B to see how it forces the next C. The Büchi panel tracks
state changes. The HMM panel shows hidden-state probabilities immediately
before and after observing the chosen symbol.

The Büchi graph highlights the edge taken in green. Its outgoing percentages
come from the constrained generation head. A double circle marks the accepting
state, and × marks a blocked choice. Try seed 2 and advance from step 1 to 2
to see the pending B obligation discharge on C.

The HMM graph shows the same three hidden states at two consecutive times.
The left column gives the posterior after the current emission. Each line
carries that state's posterior times its learned transition probability.
Incoming flows sum to the next prior on the right. The darkest nodes mark
the largest probabilities in each column. Switch **Flow mass** to
**Transition probability** to see the learned weights while keeping the
line widths tied to the current flow. Hover over a line for its calculation.

The replay is self-contained. Export checks the displayed choices against
exhaustive enumeration and the selected probabilities against decoder scores.

## Task

Generate five symbols from A, B and C, then repeat AC forever. The
[existing graph](../simple_hmm_dfa_viz/graph.py) requires at most one B
and at least one C **within the five generated symbols**. In the full
stream, every B must be followed immediately by C, and C must recur
infinitely often.

For example, `AAABC` works. `AAACB` fails because the next symbol is the
first A in the repeating tail. `AAAAA` fails even though the tail contains C.

The Büchi head tracks a pending B and visits an accepting state on C.
The HMM uses a two-state DFA for the same obligation. With this fixed
tail, C always recurs and a pending B at the boundary always fails.
The demo checks both implementations against a separate Python predicate
on all 243 prefixes. Exactly 63 pass.

Both heads train on the same eight sequences for 40 Adam steps at a
learning rate of 0.1. At each position, the loss normalizes over symbols
that can still complete a valid word. Both use the same prompt, token
mapping, greedy search and 16 paired sampling seeds. The tail is supplied
to both systems and excluded from the loss and output length.

## Example CPU run

| Head | Parameters | Held-out NLL per token | Greedy output | Valid samples | Distinct samples |
| --- | ---: | ---: | --- | ---: | ---: |
| Büchi | 5 | 0.826 | AAAAC | 16/16 | 13 |
| Three-state HMM | 27 | 1.244 | ACACA | 16/16 | 10 |

Lower negative log likelihood (NLL) means higher probability assigned to
the four held-out words. The Büchi head learns one bias per label. The HMM
can change preferences based on the prefix, as the alternating greedy
output illustrates. The small split and single training seed limit what
the results tell us about performance on other tasks.
