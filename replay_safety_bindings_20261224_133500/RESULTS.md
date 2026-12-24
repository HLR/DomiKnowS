# Safety-integrated replay, December 24

The updated bindings produced byte-identical results to the reconstructed previous bindings across 9,876 replay decisions. Standalone and joint runs agreed on every field other than mode. The benchmark verdicts embedded in all four runs matched the earlier benchmark-compatible replay.

| Dataset and mode | December 22 archive | Previous bindings rerun | Updated bindings |
|---|---:|---:|---:|
| EAI standalone | 426/438 | 425/438 | 425/438 |
| EAI joint | 426/438 | 425/438 | 425/438 |
| VLABench standalone | 4,500/4,500 | 4,500/4,500 | 4,500/4,500 |
| VLABench joint | 4,500/4,500 | 4,500/4,500 | 4,500/4,500 |

## Safety outcomes per mode

| Dataset | Passed | Pending evidence | No checks recorded | Safety rejection | Domain rejection |
|---|---:|---:|---:|---:|---:|
| BEHAVIOR | 2 | 85 | 0 | 2 | 11 |
| VirtualHome | 68 | 207 | 63 | 0 | 0 |
| VLABench | 2,262 | 2,238 | 0 | 0 | 0 |

The first three columns count admitted references. For VLABench, 2,138 references lacked pair-fit evidence. Admittance does not establish physical safety.

## Differences from the historical archive

The only changed acceptance was cleaning_high_chair, operation 2. The archive had target_admits_action pending. The current iGibson assisted-grasp evidence marks highchair_0 ineligible for left_grasp. Both binding versions reject this plan with the same evidence. The other safety rejection, making_tea at operation 11, records an unstable lemon during cutting. The same 11 EAI final-goal failures remain.

The pending-rule list changed for 292 EAI and 4,400 VLABench references per mode relative to December 22. Admitted references with pending evidence fell from 366 to 292 in EAI and from 4,500 to 2,238 in VLABench. None of these differences occurred between the two controlled runs. The archive lacks the detailed status fields necessary to distinguish prior passes from prior unchecked admissions.

[Methods and baseline limitations](METHODS.md) · [Comparison](summary.json) · [Historical acceptance changes](historical_acceptance_changes.json) · [Rejections](rejections.json) · [Controlled differences](binding_differences.json)

