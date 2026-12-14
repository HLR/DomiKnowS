# Evidence architecture for the embodied agent

The safety audit decides, for each operation a plan proposes, whether the compiled rules are
satisfied, violated, or undetermined. That is the same question a policy guard answers about an
action, and the KAoS Guard's decomposition turns out to name the parts this audit grew by
accident. Writing them down makes coverage a property of the design rather than something
discovered by auditing 1,536 plans.

The general form of this lives in [`domiknows.guard`](../../../../../domiknows/guard): component
kinds, one owner per predicate, a decision that searches the completions of what went unanswered,
and a coverage report read off a configuration. [`guard_bindings`](guard_bindings.py) binds the
safety catalogue to it, and every check the audit makes is now decided there. The migration
changed no verdict: exhaustively equal to the previous decision on every rule and every
combination of its predicates, and equal at archive scale on both benchmarks.

## The parts, and what fills them here

| Guard component | Here | State |
| --- | --- | --- |
| Action Instance Description | the canonical operation: index, prefix hash, action, selected subject and destination | present |
| Policy Checking Interface | `audit_vlabench`, `audit_eai` | present |
| Pre-computed Policies Database | the LC graph compiled by `compile_predicate_constraints` | present |
| Policy Snapshot / Load | `SafetyProfile` and the declared profiles, frozen and hashed | present |
| Policy Reasoner | `domiknows.guard.Guard` over the compiled program | present |
| Classifier(s) | `AssetOntology` over a `domiknows.guard.Taxonomy`, plus the pair classifier for contents | present |
| State Monitor(s) | `receiver_observation`, `transfer_geometry`, `hand_observation`, the EAI state facts, the measured motion frames | present, reading the state-bound channel, refused without the instant |
| History Recorder(s) | the prefix binding, `measured_prefixes`, the cross-step rules | partial |
| Filler(s) | the profile loaders, plus `TaxonomyFiller` asking a registry about an asset no table names | present for VLABench, nothing to ask for EAI |
| Instantiator(s) | `ObligationRule`: what incurs a duty and what discharges it | present |
| Obligation Monitor | `ObligationLedger`, over the three obligation-shaped rules | present |
| Obligation Redirector | — | missing |
| Synchronize Policies with a directory service | — | not applicable: rules are compiled in process |

## Why the grounding components must stay apart

They are already apart in the evidence format, which was arrived at empirically rather than by
design. A fact on `static_action_affordances` or `static_transfer_pairs` carries no operation,
prefix or state binding and resolves on any plan over the scene. A fact in `observations` carries
`state_sha256` and is discarded when the state does not match. That is exactly the Classifier and
State Monitor boundary, and naming it fixes the invariant each side owes:

* a **classifier** fact is a property of a kind. It is scene-independent, it is reviewed once, it
  may never carry a state hash, and it is wrong forever if it is wrong.
* a **state monitor** fact is a property of one instant. It must carry the state it was read at,
  it may never be reused across states, and it is stale by default.
* a **history recorder** fact is a property of a prefix. It is monotone along the plan and cannot
  be recovered from the current state alone.
* a **filler** fact comes from outside and carries the weakest provenance of the four, so it is
  the one that most needs a source string and a hash.

An ontology can serve the first and never the second. This is not a limitation of the particular
ontology: a kind axiom says what a sort of thing can do, and no amount of it says what is true of
one now.

One predicate per owner is the usual case, not a law. A pair's fit can be declared invariant for
its kinds or measured at the operation, and a material's heat limit can be declared for a kind or
read as an exposure; both really do arrive on both channels here. So a predicate names the kinds
that may answer it, a rule is decidable when some owner of each is attached, and
`Ownership.shared` reports the claims where two sources of different trust meet. Forcing those
onto one owner would have meant either losing the state binding on a fact that depends on the
state, or weakening the rule to a disjunction, which turns a measured failure into an unknown.

## What that predicts about Unknown

Every rule in the catalogue is a conjunction, and each conjunct is owed by exactly one component.
So an undetermined check names the component that did not answer, and the categories
`classify_findings` reports are already that naming:

| category | component that owes it | can it be closed |
| --- | --- | --- |
| `unsupported_action`, `contents_not_accepted` | Classifier | yes, and has been |
| `unmeasured_volume` | State Monitor | not in these benchmarks: neither models a fluid quantity |
| `blocked_access`, `insufficient_clearance`, `blocked_placement` | State Monitor | yes, where the simulator exposes the reading |
| `target_outside_scene` | none of them | no: the request is malformed |

The last row is the useful one. A plan naming an entity the scene does not hold is not an evidence
gap; the Action Instance Description does not describe an action in this world. A guard rejects
that at the Policy Checking Interface rather than passing it to the reasoner, which is where the
`ungrounded` gate belongs, and it is why 728 EAI plans cannot be closed by any amount of
knowledge.

This also bounds what the ontology can buy. Of the ten rules whose evidence a profile may attest,
two are purely kind-level — `target_admits_action` and `articulation_target_valid` — and a
classifier can settle them outright. Four mix kind and state. The rest are state only. Because a
conjunction needs every conjunct, a classifier alone can establish that a rule is **violated** and,
on a mixed rule, essentially never that it is **satisfied**. The pour result is that in miniature:
197 checks converted, every one of them to a violation, not one to a pass.

## Why the reasoner cannot also be the classifier

The DomiKnowS graph is a predicate and constraint graph, not a subsumption hierarchy with a
reasoner over it, and two observed properties keep it from carrying the kind axioms:

* `compile_predicate_constraints` produces a program that **checks** a valuation. A missing
  grounding raises rather than defaulting, and no constraint derives a predicate from another, so
  `ifL(labware(x), pours(x))` would be one more thing to check, not a way to know that a tube
  pours.
* the relation returned by `Concept.is_a()` names the base concept rather than the immediate
  parent, so a nested taxonomy declared by chaining cannot be read back out of the graph.

So `asset_ontology` declares the kinds as concepts, carries subsumption in an explicit parent map,
resolves the axioms itself, and hands the result to the reasoner as ordinary declared evidence.
That is the same separation KAoS makes between the ontology with its classifier and the policy
reasoner that consumes classifications, and it is the reason the Guard has a Classifier component
at all.

## What is missing

**Redirection.** An outstanding duty has nowhere to go. `ObligationLedger` records that something
was owed and not met, but nothing routes it to whoever could still discharge it. That needs an
agent that acts, not an audit that scores, so it is the one part of the architecture this harness
cannot host.

**A repository EAI can be asked.** A filler now exists and asks: `TaxonomyFiller` puts an
unlisted asset to a `Repository`, which answers with a kind the taxonomy already declares, and
records what came back so an outside answer is reviewable. For VLABench the repository is the
benchmark's own entity registry, read by subsumption -- it places 22 of the 39 registered classes
the declared table does not name, and where both speak it never contradicts the declaration
(1 exact, 3 cases of a correct but weaker ancestor, 0 conflicts). It changes no archive verdict,
because all 319 VLABench entity slots in the archive are already declared; its value is for the
scene that holds something new.

EAI is where the gap is -- 216 unlisted classes over 1,925 entity slots against 451 declared --
and there is no repository here to ask. VirtualHome's property tables are not installed, and the
EAI world graph carries the rule structure rather than object classes. WordNet is available, and
the EAI names do carry senses (`rag_n_01`), but WordNet classifies substances and word senses
while this taxonomy classifies scene objects by what they afford: `milk` is a beverage there and
a carton here, `cupboard` a storage space there and an appliance here. Bridging the two takes a
mapping that is itself the knowledge, so it would be a declaration wearing a repository's
clothes. The filler's answer for EAI is therefore an honest "nobody here knows", which is at
least now a recorded question rather than a silent unknown.

**Motion at archive scale.** The nine physical-execution rules are decided only where a rollout
runs. Telemetry for them exists and is measured — `motion_profile` replays each command twice and
certifies the frames, `motion_governor` tracks the commanded trajectory, and `worker` gates a live
rollout on them — but the archive is plan-level, so the 1,536 scored plans in each arm carry no
motion check. That is a property of the corpus, not a gap in the components: with the audit's
components attached, every rule is decidable (`audit_coverage`).
