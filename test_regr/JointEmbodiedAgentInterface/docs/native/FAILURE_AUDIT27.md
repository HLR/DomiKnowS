# Search, repetition and physical execution audit

This investigation uses the [26–27 December native run](../../../../domiknows/embodiedAgent/agent_studio/PROGRESS26_NATIVE_COMPARISON.md), snapshot 83606b58. The decoder probes used that snapshot and the saved benchmark rows. They do not modify the trained models or production DFA. Both profiles scored 406/438 symbolic EAI successes and 3/100 unassisted MuJoCo successes. These measures have different meanings.

## EAI search

All 64 error records across both profiles reported the same 10,000-state limit on the same 32 scenes. Thirty-one are BEHAVIOR training scenes. VirtualHome 429_2 is held out. The [per-scene audit](search_failures27.csv) lists initial proposals, reference verdicts and counterfactual results.

The shared completion guide produced no certified starting path for any of the 32. Six generated only EOS. The other 26 proposed actions without a successful terminal check. In 27 cases all recorded candidate failures occurred at EOS. Five also produced nonaccepting sequences. This locates the failure at certification and does not by itself identify the first incorrect action.

In the snapshot, certified_choices in completion.py falls back to allowed_tokens. BoundedReachability.allowed_tokens in domiknows/generation/dfa/productive.py shares one expansion counter across successor searches. There are 58–59 immediate choices in these BEHAVIOR scenes and 47 in 429_2 before bounded productivity filtering. After a limited depth-first probe, breadth-first search can exhaust the shared counter while classifying a single branch. A feasible path elsewhere does not guarantee a completed mask. The saved errors do not record per-branch expansion counts.

The original DFA accepts 21 of the 32 demonstrations. Eleven fail the final goal check. This latter group needs an independent review of the goal, initial facts and effects before drawing conclusions about feasibility. Across all failures, 22 goals contain universal quantification, 10 use onfloor and eight contain counting quantifiers. Twelve rows produced the configured maximum of 32 logical alternatives. These groups overlap.

### Counterfactual probes

I changed only candidate construction in memory and required every proposed sequence to pass the original policy within 135 labels. No demonstrated actions were fed into these generators.

* Translating onfloor into an ontop proposal for the same floor entity produced verified paths for moving_boxes_to_storage, bringing_in_wood, packing_adult_s_bags, laying_tile_floors and setting_mousetraps. The action vocabulary lacks place_onfloor. Preserve the actual onfloor goal during certification.
* Keeping the first inside destination per source object in counted alternatives recovered packing_lunches. The two directions of a counted assignment can generate competing moves for an object. A general solution should enforce all counts together.
* In 429_2 the only observed grabbable entity was pourable dish soap, excluded by the current role filter. The two existential variables have independent scopes. The demonstration uses soap and a plate that is missing from the typed scene. Independent binding also admitted implausible room-washing sequences. This is a grounding defect. I excluded those sequences from the six recoveries.

Other gaps include negated containment and prerequisite chains. In cleaning_freezer the guide proposes cleaning the fridge while the goal also requires removal of its contents. These six successful probes establish candidate feasibility only. They are not new native inference scores.

## EAI repetition

I split plans at action boundaries, retained their arguments and searched for adjacent repeated blocks of any length. The earlier two-token metric can straddle action boundaries and miss larger cycles. The [action audit](repetition27.csv) compares 406 returned plans per profile with the corresponding demonstrations. Revisited grounded states can include useful temporal actions. They are not, on their own, evidence of an error.

| Measure | Standalone | Joint | Demonstrations |
|---|---:|---:|---:|
| Plans with a repeated action block | 41 | 39 | 9 |
| Held-out plans with a repeated block / 87 returned | 6 | 14 | 1 |
| Longest block adds at least ten actions | 23 | 27 | 0 |
| First acceptable stop only at the end among repeated plans | 33 | 34 | 5 |

The previous decoder produced one repeated-block plan per profile among 390 outputs. The new decoder tests whether a model-selected action can be followed by a verified suffix, including the original suffix. It can postpone the same work until the horizon forces completion. The history checks cover only short token patterns and the cached first witness token is exempt. In guidance.py, a certified decision clears the normal progress preference before stationary_choice runs. On joint 183_2 the sequence turnto, lookat and find on the coffee maker repeats 17 times. The first accepted stop is action 67. Earlier EOS alone cannot solve most loops.

A targeted change would score repeated grounded action blocks, distinguish new temporal witnesses from redundant history, and require a decrease in remaining verified work after a limited detour. Keep a certified continuation available and regression-test both exact matches and observed goal satisfaction.

## Physical execution

The [motion audit](replanning27.csv) includes 100 standalone and 50 resumed joint episodes. Six joint repeats are flagged and excluded below. Only 44 scored joint episodes have full diagnostics because the original container disappeared. All 200 scored outcomes remain available in the [paired results](../../../../domiknows/embodiedAgent/agent_studio/progress26_native_paired.csv).

| Diagnostic | Standalone | Joint subset |
|---|---:|---:|
| Commands | 36,897 | 16,684 |
| Stagnation flags | 30,459 (82.6%) | 13,333 (79.9%) |
| Episodes flagged on over 80% of commands | 65/100 | 28/44 |
| Commands per planning cycle where timing exists | 1.14 | 1.17 |
| Minimum grasp distance at most 5 cm | 3/90 | 2/44 |
| Episodes with any recorded grasp contact | 7/90 | 4/44 |

The profile subsets cover different task mixes. Standalone timing excludes the physics failure. Ten standalone painting episodes lack grasp measurements. Flags can occur on a chunk's last action, so the count differs from the number of additional planning calls.

ProgressWindow.observe in control_learning.py compares progress with a running best plus 0.002. After eight consecutive misses it returns true on every subsequent miss. A 400-observation constant signal triggered 392 requests. The same occurred when the signal recovered gradually below an earlier peak. The distance fallback clips movement away from the initial pose to zero. A learned retreat can therefore look stationary. In simulation/program.py a request ends the current chunk and triggers planning again from the next observation. It does not impose a new approach or verify a better grasp. Previous standalone execution averaged 2.50 commands per planning cycle. The nominal limit is four.

Both profiles achieved three physical successes. Standalone had 84 step limits, 12 terminal IK failures and one physics failure. Joint had 92, four and one respectively. The five successful tube episodes across both profiles recorded no grasp contact. The task checks removal from the rack, so success can occur without a sustained grasp. The sixth success was a button press. Contact is sampled during pick and is not a complete record of collisions or manipulation. These data establish excessive replanning and poor target approach. A controlled intervention is required to quantify how many failures replanning caused.

The next experiment should use fixed weights and matched seeds. Compare current behavior with an edge-triggered replan, a cooldown, and a distinct recovery trajectory after repeated stalls. Preserve immediate recovery on IK failure and hard safety checks. Measure target distance, contact duration, actual chunk length, changed plans and task success.
