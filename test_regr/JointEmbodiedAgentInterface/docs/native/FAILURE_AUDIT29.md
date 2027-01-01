# EAI and VLABench failure audit, 29 December 2026

[Current results](APPROACH28_NATIVE_COMPARISON.md) and [previous results](RECOVERY27_NATIVE_COMPARISON.md) use the same benchmark identifiers and seeds. This audit used the pinned e82d6a6c source, local CPU replay, saved events, remote logs and checkpoint files. It did not train models, change production code or start GPU jobs.

## EAI exact reproduction

Both profiles reached 415/438 independently evaluated symbolic goals. Joint matched 102 references, including 83/350 training and 19/88 held-out. All 102 matches were the same IDs as previously. Of 414 joint examples generated in both runs, 412 sequences were identical. Two changed without becoming exact. One previous timeout gained a valid alternative plan. The other 23 timed out again.

The five checkpoint pairs came from Studio jobs f29fce5d2405598db920d52eabe4ba19 and e6daf1c0547e560996a9bd964a59a410. For each epoch I compared the named tensor storage bytes, offsets, shapes and strides in the planner and controller state dictionaries. All 508 planner entries matched at every epoch. Only 418 of 445 controller entries matched at each epoch. The equal planner losses and unchanged validation exact counts are consistent with that comparison. The new control loss affected controller tensors. There is no evidence of improved EAI planner weights.

The [historic checkpoint reevaluation](approach28_archive.csv) and new training validation tied on observed EAI goals at 87/88. Historic VLABench accuracy was 10/11 at each epoch. EAI exact counts were 19, 16, 17, 17 and 15. The revised selector chose epoch 000 again, correctly following its objective. The older 170-match result used epoch 003 with 153 training and 17 held-out matches. The 68-match gap consists of 70 fewer training matches and two more held-out matches. Selecting by training-set reproduction would reward memorization. The validation set is also used for selection, so it is not an untouched test set.

**Next test.** Freeze an independent evaluation split. Compare checkpoints 000 and 003 with identical decoding on all rows, labeling training results separately. For better generalization, train against feasible competing actions and inspect the first disagreement on held-out tasks. The [earlier diagnostic](FAILURE_AUDIT28.md) found that 78/79 formerly exact plans were admitted under reference-first ranking.

## EAI search

[CPU trace by scene](search29.csv) covers the 23 shared failures. The same policy verified 13 reference suffixes including EOS. Ten failed goal replay. Neither a rejected demonstration nor a timeout proves an unsatisfiable task.

| Grounded repair outcome | Accepted reference | Rejected reference |
|---|---:|---:|
| No nonempty operation chain | 2 | 2 |
| Frontier exhausted before 384 trials | 0 | 1 |
| Reached 384 trials | 11 | 7 |

The four EOS-only tasks were chopping_vegetables, VirtualHome 429_2, cleaning_bedroom and packing_child_s_bag. The first two have verified solutions. Rearranging furniture used 92 trials before its frontier emptied. For the other 18, expanding the grounded repair limit eightfold to 3,072 recovered zero. Four exhausted their candidates before the higher bound. This experiment varied only grounded repair, leaving the independent 10,000-state reachability budget unchanged.

In operations.py the repair routine accepts at most 256 proposals, assumes pairs of action and object tokens, removes find, optionally inserts opening and tool actions, then prioritizes the rest of the same chain. It sometimes drops an operation. It does not construct general prerequisite chains from successor states. In particular, a rejected child immediately discards the branch. A failing first action has no opportunity for a new prerequisite at that point. The highest-ranked first choices do not use model scores in this branch. Candidate absence propagates into the expensive reachability fallback.

The CSV records reference action types absent from the initial proposals, before prerequisite insertion. These are diagnostic differences, not proof that each action is necessary. For example, cleaning_garage demonstrates soaking and switching the water on and off, while the tool heuristic simply picks up a cleaning implement. Preparing salad and serving hors d'oeuvres demonstrate unfreezing. Sorting mail and assembling gift baskets have no missing action types, so argument assignment and ordering warrant separate analysis.

**Next changes.** Diagnose empty quantified domains, retain valid navigation, represent actions by actual arity and use unsatisfied literals to generate prerequisites at the rejected state. Preserve full DFA checks. Record failed preconditions and terminal unsatisfied literals before increasing either budget.

## VLABench inverse kinematics

The [per-family comparison](ik29.csv) uses suffix 0 for the prior run and 1 for the current run. Counts are failed solver attempts. One target can produce up to nine attempts, including smaller displacements and translation-only or rotation-only retries.

| Measure | Standalone previous → current | Joint previous → current |
|---|---:|---:|
| Failed IK attempts | 6,139 → 35,193 | 13,910 → 26,179 |
| Commands executed | 39,019 → 35,854 | 38,824 → 36,866 |
| Successful IK recoveries | 1,640 → 9,603 | 3,976 → 7,664 |
| Episodes with at least 400 failed attempts | 4 → 35 | 7 → 30 |
| Terminal IK failures | 5 → 8 | 6 → 18 |

Standalone failures increased on 55/100 seeds and joint on 58/100. Chemistry tubes, mahjong and poker contributed 18,062 of 29,054 extra standalone attempts. Joint increases were largest on tubes, toys, fruit and poker. Attempts per successful recovery were roughly stable, although failures also include unrecovered targets. The same retry ladder is being invoked more often.

| Ten matched scenes | Prior sampled policy | New sampled policy | New deterministic policy |
|---|---:|---:|---:|
| Standalone failed attempts | 489 | 1,660 | 2,966 |
| Joint failed attempts | 1,204 | 1,146 | 2,098 |

The [matched controls](approach28_rollouts.csv) isolate sampling within the new controller and feedback code. One standalone tube scene alone rose from 84 sampled failures to 1,964 deterministic. Excluding that pair reverses the standalone comparison to 1,576 sampled versus 1,002 deterministic. Six joint pairs worsened, three improved and one tied. Neither mode achieved a success on these matched scenes. Deterministic execution contributes to some failures. These ten pairs cannot establish the fraction of the full regression it explains.

The model predicts bounded relative increments, accumulated into absolute poses. The feedback target is its own first predicted closure pose, not a separately localized image keypoint. The correction blends toward that pose without checking reachability until IK. If the pose remains infeasible, recovery triggers replanning from a nearby state. Deterministic inference can propose a similar command again. The retry path has no memory of previously rejected poses. Painting also regressed on IK even though its action is press, so the pick correction alone cannot explain the increase. Per-attempt poses, joint limits, solver residuals and rejected axes were not saved. A particular joint limit or calibration error cannot be identified from these counters.

## Grasp acquisition and retention

[Grasp measurements](approach28_grasp.csv) show median closest distances of 31.3 cm standalone and 27.4 cm joint. Only three standalone and zero joint episodes out of 90 measured per profile reached 5 cm. Thirty-six standalone and thirteen joint measured episodes never commanded closure. A distance to a reported keypoint is not a fingertip contact measurement.

| Stage | Standalone | Joint |
|---|---:|---:|
| Any sampled grasp | 6 | 2 |
| Confirmed grasp | 3 | 1 |
| Recorded loss before retention | 3 | 0 |
| Recorded 5 cm retained lift | 0 | 0 |

Standalone confirmed poker seed 8120, toy 9126 and chemistry tube 3071. They recorded 3, 7 and 27 confirmed-state steps respectively and one loss each. Confirmed-state steps include the grace period for lost contact. Tube 3071 still met the task predicate. Joint confirmed only fruit seed 5090. Its pick → place contract leaves the pick/lift-only observation branch after acquisition. Its single confirmed-state step lacked a subsequent loss or retention record. The joint result cannot distinguish a dropped object from unobserved transport.

Additional code findings in simulation/program.py and control_learning.py:

* An operation transition in baseline execution does not necessarily terminate the open-loop chunk. A lift can inherit residual pick commands before the next controller call.
* The close override only covers explicit lift. Pick → place, pull, insert or pour transitions lack equivalent retention tracking. A synthetic CPU check preserved an open place command after grasp confirmation.
* The height reference is sampled after the first command. A single contact at 5 cm sets a sticky retention flag. A synthetic check with four subsequent negative contacts left both confirmed and retained true. This would overcount future retention, although it did not cause the current zero.
* The benchmark rewards task predicates. Four standalone successes are button presses for painting. Tube removal and book selection can succeed without a measured retained lift.

**Priority fixes.** End the chunk immediately on acquisition, replan using the new skill and measured pose, monitor contact through every transport operation up to intentional release, and measure sustained height from a pre-motion baseline. Log solver attempts with proposed pose, pose achieved, residual, contact streak and grip state. Compare task-relative approach, deterministic sampling and IK-aware projection independently on the same scenes. Keep simulator ground truth for diagnostics rather than supplying it to the deployed policy.
