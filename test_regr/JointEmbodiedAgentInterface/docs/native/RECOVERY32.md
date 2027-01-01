# Recovery changes and verification

Follow-up to [the failure audit](FAILURE_AUDIT31.md). This run checked the shared implementation and native adapters without training new weights.

## EAI

The planner filters quantified choices by the available output vocabulary, keeps representable portions of partial proposals and binds independently scoped actions separately. Explicit washable targets take precedence. When the property is missing, the planner can propose non-pourable objects. The DFA still checks the entire plan against the original goal. The VirtualHome adapter checks seating and lying supports, using observed affordances or recognized furniture types.

The bounded search interleaves candidate assignments, prerequisites and new proposals from states where the previous chain failed to finish. Both decoders report pre-mask and post-mask choices and exclude the finite masking sentinel from the legal count. Standalone supervised training now retains the best validation epoch using the shared selection key and keeps the same optimizer across epochs.

Both reference runs matched all 4,938 previous verdicts by ID. EAI accepted 427/438 and VLABench accepted 4,500/4,500. The final wash-target ordering and filtering affect search proposals only. The [focused replay](recovery32_search.jsonl) used the joint runtime and the shared planner on all 23 previously failed tasks after those changes. Each produced nonempty proposals. Two had directly verified paths within 135 tokens. The other 21 remained unsolved at 384 repair trials. The paths used no demonstration labels as planning inputs.

Chopping vegetables now uses casserole_71. VirtualHome 429_2 grabs dish soap and rinses a counter, which satisfies the supplied existential temporal goal. The reference rinses a plate. This is a symbolic alternative, not a demonstration match or a new model score.

## VLABench

The controller narrows the rejection cache bins, keeps projections available within a single retry sequence and tries bounded alternative motions when an earlier sequence would suppress all candidates. Repeating the first trailing failed pose from each of 67 saved terminal traces produced solver candidates in all 67 cases. Previously 63 yielded none. This test measures availability of attempts only.

The Franka sensor separates contacts by finger and checks opposed normals. Acquisition requires three closed-command samples with opposing contacts. The controller stabilizes the wrist and requires measured hand and object rise together and three consecutive samples at 5 cm before permitting the release stage. Failed IK proposals do not count as executed transport. The episode diagnostics include skipped poses, IK retry parameters and contact event windows.

A CPU MuJoCo experiment registered opposing contacts on a centered box and rejected one-sided contact on an offset box. Full learned physical rollouts have not been repeated. The new thresholds need validation on real benchmark episodes.

## Tests

627 core cases and 15 Studio cases passed locally, with one warning in each suite. The locally skipped MuJoCo case passed on gpu2 with CUDA disabled. The environment and test source matched the remote snapshot byte for byte. Run logs and replays are under test_regr/runs/recovery32.
