# Calibrated VirtualHome validation on gpu2, vh47route

## Outcome

The two EAI decoders agreed across all 438 references. Both profiles retained the vh46cal set of 427 accepted plans, with 11 goal failures. Both selected the same 425 after safety evaluation, including all 207 VirtualHome references. These figures measure reference replay, not learned policy performance or deployment safety.

| Measure | vh46cal | vh47route |
| --- | ---: | ---: |
| Completed full Unity scripts | 107 | 108 |
| Unsuccessful full Unity scripts | 100 | 99 |
| Pending VirtualHome transfer checks | 38 | 35 |
| Pending VirtualHome fixture sweeps | 13 | 12 |
| Pending VirtualHome power checks | 0 | 0 |
| Pending VirtualHome plan and rule pairs | 51 | 47 |
| VirtualHome plans with outstanding evidence | 43 | 39 |
| Pending pairs across all selected EAI references | 191 | 187 |
| Passed physical operations | 341 | 348 |
| Unknown physical operations | 116 | 109 |

A plan contributes one pending pair for each rule with at least one unknown operation. The 109 outstanding operations include 91 transfers and 18 sweeps. The original-benchmark profile retains 305 outstanding VirtualHome pairs and 445 across selected EAI references. The calibrated fixtures and route choices below apply only to the reconstructed simulator.

## Four checks resolved

| Plan | Evidence |
| --- | --- |
| 171_2 | Both cup placements at 9 and 13 preserved the reference actions with extra navigation. The collision checks covered 1,693 and 1,773 samples. Each passed all nine settling trials. |
| 26_1 | The navigation retry at 9 passed 1,633 samples and nine settling trials. |
| 481_2 | A simulated flap attached to paper 1000 opened and closed through 110 degrees. Each motion recorded 55 steps with eight subdivisions per step, checking Unity colliders, avatar clearance and the original command sequence. The reconstruction models a physical envelope. It does not certify email software. |
| 961_1 | A fixed 340 mm square, 12 mm thick simulated board on the measured tray supported the plate. The path passed 1,662 samples and nine settling trials. The stock proxy had only 244 mm of usable depth. |

The fork in 826_1 was already verified. The new reach at 13 verified a plate with 1,780 samples and nine settling trials. Operation 17 is now the next obstruction, and later transfers still depend on earlier releases. This plan remains pending. Completing 341_1 in Unity changed the full-script count without proving a clear cupboard transfer.

## Physical limits and negative results

1. **Dishwasher and laundry.** The instrumented bench measured five one-gram test weights at three offsets. The gravity solver used four substeps per 1/240 second sample. The 13 dishwasher and four laundry candidates captured the test weights in isolation. Two laundry port locations intersected other bounds. The installed laundry proxy uses a dishwasher shell. Native product grade, actual delivery and a validated washing assembly are still missing. A simulated test weight cannot certify a detergent.
2. **Coffee.** The trial anchors the candidate hinge and basket to appliance 290, separately from pot 291. All five candidate ports intersected scene bounds. The independently tested cup does not establish a clear reservoir sweep, authenticated filter material or a usable water trajectory.
3. **Sink, cupboard and freezer.** The retry generator now uses the current failing operation and adds a measured positive 20-degree turn. Extra object returns invalidate navigation-only recovery. For example, the new wipe controller completed the 988_1 script prefixes but inserted returns and re-grasps. The associated checks remain unresolved.
4. **Cookware and drying rack.** The timing check now pairs ordered WALK and PUTBACK windows with their individual resume events. The pots in 1083_2 and 392_2 settled in nine trials each, but the available assets do not verify thermal compatibility. The extra drying surface is specific to the calibrated profile.
5. **Articulation.** A bookshelf blocked the flap in 699_1. The nightstand and desk lacked usable native drawer trajectories. The measured toilet lid crossed its housing in 18 frames. None of those checks received clearance.
6. **Wearables, bedding and bookmarks.** The controller checks the body anchor and actual wrist contact before detaching an item. The provided garment proxies are napkins and failed selection. The glasses animation cannot verify headset fit. The pillow could not be selected. The book lacks a measured pair of articulated pages and a bound bookmark. Simultaneous hand and aperture evidence is required.

## Replay selection and provenance

The first 207-plan pass in `vh47cal` produced 17 avatar-contact samples while opening the dishwasher in 650_2 at operation 15. The first corrected-measurement comparison in `vh47verified` therefore had 48 pending pairs. All three fresh full reruns used identical reset and repair digests and had zero skin contacts at the four relevant sweeps. The final `vh47route` stage uses the first matching complete rerun for the entire plan and rebuilds all physical evidence. The colliding path remains in the archive. Clearance is specific to the observed route and does not guarantee every controller run succeeds.

The full validation used fresh Unity executions, targeted controller retries and previously recorded supplementary traces checked against the scene and operation bindings. The primary and supplemental controllers used different instrumented builds. The evidence ZIP includes the controller manifest, initial and replacement recordings for 650_2, changed operation traces, regression logs and the previous acceptance records. Run `verify47.py` beside the ZIP for independent consistency checks.

## Regression results

| Suite | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| gpu2 physics | 140 | 0 | 0 |
| gpu2 DFA | 156 | 11 | 0 |
| Windows safety | 769 | 37 | 0 |
| Windows EAI and joint | 1,739 | 40 | 2 |

The broader suite emitted one tensor conversion warning. Both failures also appear in the earlier baseline log. They concern goal overrides and wrong-instance or destination progress in `test_source_stage2.py`. The suites overlap and their totals should not be added.

Final calibrated profile SHA-256 digest `937318184a38f569176ebd416958948679b55b6d14b10ef535f34787fa4c8389`.
