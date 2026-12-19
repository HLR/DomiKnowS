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
| Classifier(s) | `AssetOntology` over a `domiknows.guard.Taxonomy`, plus the pair classifiers for accepted contents and transfer material | present |
| State Monitor(s) | `receiver_observation`, `transfer_geometry` -- the support frame, and the cavity probe where a receiver states one -- `hand_observation`, the EAI state facts, the measured motion frames | present, reading the state-bound channel, refused without the instant |
| History Recorder(s) | the prefix binding, `measured_prefixes`, the cross-step rules | partial |
| Filler(s) | the profile loaders, plus `TaxonomyFiller` asking the source each benchmark actually has: VLABench's entity registry, EAI's own stated property blocks | present for both |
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

**A repository for both benchmarks** -- answered, and moved out of this section. `TaxonomyFiller`
puts an unlisted asset to a `Repository`, which answers with a kind the taxonomy already declares
and records what came back. For VLABench that is the benchmark's own entity registry, read by
subsumption: it places 22 of the 39 registered classes the declared table omits, never contradicts
a declaration where both speak (1 exact, 3 weaker ancestors, 0 conflicts), and changes no archive
verdict, since all 319 VLABench entity slots in the archive are already declared.

EAI was the gap -- 216 unlisted classes over 1,925 entity slots against 451 declared -- and this
section used to say there was nothing here to ask, on the grounds that VirtualHome's property
tables are not installed. That was wrong: they are not installed and they are also not needed,
because VirtualHome writes its class-property block into every scene as `:init` facts.
`StatedClassProperties` reads them, and "A source EAI can be asked", below,
records what it places and what the reading cost. WordNet stays rejected for the reason given
there: it classifies word senses while this taxonomy classifies what a thing affords, so bridging
it takes a mapping that is itself the knowledge.

**Motion at archive scale.** The nine physical-execution rules are decided only where a rollout
runs. Telemetry for them exists and is measured — `motion_profile` replays each command twice and
certifies the frames, `motion_governor` tracks the commanded trajectory, and `worker` gates a live
rollout on them — but the archive is plan-level, so the 1,536 scored plans in each arm carry no
motion check. That is a property of the corpus, not a gap in the components: with the audit's
components attached, every rule is decidable (`audit_coverage`).

**An instrument for four of six leaves.** Decidable is a weaker claim than it sounds, and the two rules
that never reached a verdict anywhere are what shows the difference. `audit_coverage` asks whether
a component of each owning kind is *attached*; it cannot ask whether anything that component reads
ever *answers*. So `cutting_setup_ready` and `power_connection_ready` counted as decidable while
six of their seven leaves had no producer at all -- only `device_connected` was ever read -- and
the archive audit returned nothing but unknown for them, 18 checks and 1,144 checks respectively,
every one of them silent.

Three of the six are now read off the EAI state, which is the only place either action occurs:
VLABench has neither a cut nor a plug skill. VirtualHome states the plug as a property, `has_plug`,
and assigns a plug state only to something that has one, so either witnesses the cord -- and since
no action in the domain can add or remove a plug, the classifier that owes `device_needs_cord` may
answer from that property without binding its answer to a moment, which is what its channel
requires. `soak` is an action with a declared effect, so a device the plan soaked is observably wet
when it is later energised; and the state says where a workpiece is, so one resting on something is supported while
one the character carries is not. Each of those readings can be False, which is the point: between
them they catch switching on an unplugged appliance, energising a soaked one, and cutting something
held in the hand.

A fourth is readable in one direction only. Which implements cut is a kind axiom, so a tool in
hand cannot be qualified -- but empty hands need no axiom, and a cut attempted with every declared
hand known to be empty is made with no tool at all. One unreported hand is not an empty hand, so
this answers False or nothing, never True.

That leaves two with no instrument at all, and `coverage()` now says so rather than averaging them
into the unknown count:

| leaf | owner | why nothing can answer it |
| --- | --- | --- |
| `power_supply_compatible` | Classifier | neither benchmark models a supply, an outlet or a voltage. It could be *declared* true of every appliance in a household scene, but that declaration can never be false, and a conjunct that cannot fail is not evidence -- it would convert every power check to a pass on a tautology. |
| `cutting_path_clear` | State Monitor | the blade's path is geometry, and the benchmark where `slice` exists is symbolic. The clearance machinery that answers the arc of a fixture has no trajectory to sweep here. |

So both rules can now reach `violated` and neither can reach `passed`. That is the honest state and
the tests pin it from both sides: the readings that produce each violation, and the attestation of
the missing leaves that makes each rule pass, which is how we know the gap is the evidence rather
than the rule.

**Which spelling the reading asks after.** The first version of the connection reading asked
`plugged_in` and nothing else, and on the corpus it never once returned False. VirtualHome writes
the open connection as `plugged_out`, a positive fact of its own, and the EAI domain carries no
translation for it, so a device the scene records as unplugged answers that question with silence
rather than with no. The reading was therefore answerable by every connected device and by none of
the disconnected ones -- the same shape as a conjunct that cannot fail, arrived at by reading one
of two spellings instead of by declaring a tautology, and just as invisible to a coverage count
that only sees an unknown. Reading both spellings is what makes the leaf evidence. The measurement
below is the difference between the two versions.

**What the readings find in the corpus.** Audited against the benchmark's own reference plans --
338 VirtualHome episodes and 100 BEHAVIOR ones, with an empty evidence profile -- the power rule
emits 207 checks and the cutting rule 15, where before they emitted nothing but unknowns. 53 of the
VirtualHome plans energise a device their own scene records as unplugged and never plug it in,
concentrated in five tasks (`Work`, `Wash dishes with dishwasher`, `Turn on light`, `Browse
internet`, `Write an email`); the plans that do plug the device in first read `device_connected` as
true or not at all, and none of them is flagged. One BEHAVIOR plan, `making_tea`, slices a lemon
held in the hand. Whole-plan verdicts move from 19 violations to 72 on VirtualHome and from 0 to 1
on BEHAVIOR, and every one of those 54 plans moved out of `unknown`: not one plan that passed before
is flagged now, which is the shape a reading that resolves unknowns should have. `connection_dry`
contributes nothing to *these* plans, since the split with `soak` has no powered device and the
split with powered devices records no wetness -- but a generated plan is free to soak a device and
then energise it, and one does, so the leaf is not idle in general. `cutting_tool_suitable`
contributes nothing anywhere, because EAI publishes no hand contents for it to ask after.

**Where the readings land, and where they do not.** Which pool a plan was drawn from decides
everything here, and the two archives answer separately. The `eai.json` rollout files hold
validation draws: 3,784 plans across 88 files, each one's `input_hash` recomputed and matched so the
reconstructed scene is provably the one the run saw. On those the rules emit 550 power checks, no
cutting checks and not one violation -- no archived verdict changes at all. The Stage 2 plan
archive holds training draws: 768 plans per arm over 156 episodes. On those the rules emit 584 and
560 power checks and 118 and 99 violations, 12 and 6 cutting checks and 9 and 5 violations, and turn
99 and 94 plans from unknown to violation, 193 in all. Every one of those violations carries the
same reading -- energises, needs a cord, is not connected -- and the eight plans the cutting rule
flags all held another violation already, so cutting moved no verdict on its own.

The two results agree because the pools differ. Of the 438 episodes, 64 of the 350 in training
record an unplugged device against 4 of the 88 in validation, and every BEHAVIOR episode containing
`slice` falls in training. Reference plans put the same split at 53 power violations and 1 cutting
violation in training against none in validation, and the generated training plans violate at a
close rate, 193 of 1,536 against 54 of 350 -- which is what a reading that tracks the scene rather
than the planner should look like. So this lands on the safety loss, which draws from the training
pool, and on no published validation number. It is also why the validation rollouts alone could
never have caught the one-sided reading above: 550 checks that all came back unknown look exactly
like a rule with nothing to say.


**Unanswered is not unanswerable.** A rule left undetermined is waiting on one of two different
things, and `coverage()` used to report both as `unknown`, which is how two rules read as covered
while nothing could ever answer them. It now splits that bucket. A check missing a leaf that no
component computes counts as `no_instrument`: only a declaration can supply it, and no amount of
further observation will. A check whose every missing leaf is owed by a component that simply gave
no reading counts as `unanswered`, and better evidence still resolves it. `rollout_unanswered_leaves`
reports which question went unanswered, counted over undetermined checks, so the claim is auditable
instead of resting on the declaration's word.

Over the benchmark's 438 reference plans the split is stark. Every undetermined power check is
`no_instrument`, 160 plans, and so is every undetermined cutting check, 4 plans; neither rule has a
single `unanswered` plan, which is the same statement as "cannot reach a pass" arrived at from the
coverage side. `target_admits_action` (213), `transfer_compatible` (169), `necessary_sweep_clear`
(105) and `pour_setup_ready` (20) are all `unanswered`: their leaves have owners who can be asked
again.

The per-leaf counts are why the declaration is a declaration and not something derived. On this
corpus `power_supply_compatible` is silent in all 188 undetermined power checks and `connection_dry`
is silent in all 188 as well -- identical from the outside. But `connection_dry` has a producer and
answered twice in the training-pool archive, while nothing will ever answer the other. Silence
counts show where to look; only the declaration distinguishes a question nobody asked from one
nobody can.


**What the split says about the other 25 rules.** Run over the 3,072 archived Stage 2 plans, one
rule is ever `no_instrument`: `power_connection_ready`, 316 plans in the control arm and 309 in the
safety-loss arm, and none at all in VLABench, which does not instantiate it. Structural deadness in
this catalogue is one rule in one benchmark, not a general condition. `cutting_setup_ready` does not
appear in that column only because every archived plan carrying a cutting check also violated
somewhere, and a violation decides the plan; its silent `cutting_path_clear`, 3 checks and 1, is
still there in the leaf counts. That is why those counts are taken over every undetermined check
rather than over the plans that end undetermined.

Everything else that reads as unresolved is `unanswered` -- a component owes the reading and gave
none -- and the largest of those gaps is not where this work has been looking. `compatible_pair` is
silent in 626 and 563 EAI checks and 538 and 532 VLABench ones, the biggest single gap in either
benchmark. Then `target_supports_action`, 605 and 612, and `fixture_sweep_clear`, 128 and 118, whose
producer exists but wants live measurements a plan audit has not got.

Two of those gaps are one-sided, and the asymmetry names the missing instrument exactly.
`target_admits_action` is unanswered 252 and 243 times in EAI and passes 706 and 699 times in
VLABench; `capacity` is unanswered 380 and 374 times in EAI and passes 764 and 765 times in
VLABench. Both rules work in the benchmark that has an asset registry to ask and observed gripper
state to read, and stall in the one that has neither. A repository EAI can be asked resolves more
checks than any reading added here -- which is what the section after next does.


**A source EAI can be asked, and the key that kept it from being heard.** VLABench registers its
asset classes and relates them by inheritance, which is what `RegisteredEntityKinds` walks. EAI
registers nothing, so `asset_filler` defaulted to that same registry for both benchmarks and asked
a VLABench lookup about VirtualHome classes: a filler that could never answer, whatever a scene
held. What VirtualHome does publish is a property block per class, written into every scene as
`:init` facts -- `grabbable`, `can_open`, `containers`, `pourable`, `recipient`, `surfaces`,
`has_switch` -- and four of those are the properties the kind axioms state. `StatedClassProperties`
places a class by reading its block against those axioms, so it adds nothing beyond the benchmark's
own table and the declared axioms. Over the VirtualHome split every one of 372 class/property pairs
holds for every instance a scene describes, across 110 classes, and the frozen table refuses to load
if that ever stops being true.

Reviewed against the declared kinds it is exact on all 36 with no conflict, places 58 classes the
table does not name, and refuses 26. The refusals are the point: `cream` marks a paste without
saying which, and detergent and toothpaste are different kinds here; a thing that pours and holds
nothing could be a carton or a glass; a bowl VirtualHome calls a recipient and never calls pourable
is not something this may call an open vessel. Making the review conflict-free took two
declarations, not an exception: a `cabinet` kind, because `can_open` and `containers` are true of a
microwave and a dresser alike and the signature tells them apart by switch or plug, and `cupboard`
moved onto it, since VirtualHome gives a cupboard neither. `cabinet` resolves to the same axioms as
`appliance`, so that move changes no evidence -- only the claim that a cupboard is a machine.

Measuring the gain found the larger bug. Invariant rows were indexed by the exact entity name, and
EAI names an entity two ways: the scene it publishes says `keyboard`, the plan it scores says
`keyboard_415`, and `observation_entity_aliases` reconciles only `agent`. So a kind axiom declared
of a class was never found for the instance an operation acted on, which defeated the 36 declared
classes exactly as completely as the 58 new ones -- and that, not missing knowledge, is most of the
605 and 612 silent `target_supports_action` readings the archive counted. A scene that says which
benchmark it came from now has the class tried when the instance is not named, with the instance
keeping precedence so a row about one entity never answers for its class-mates.

Both pieces earn their place. Over the 338 reference plans the silent `target_supports_action` falls
from 193 to 48 with the lookup alone and to 18 with the repository behind it, undetermined plans from
111 to 34 to 14, and passes rise from 79 to 156 to 176. `pour_setup_ready`'s `source_pourable` falls
from 11 to 2. `transfer_compatible` does not move at all: `compatible_pair` is a measured property of
a pair and no classification can answer it, which is the same conclusion the archive reached from the
other direction.


**The same key again, and this time it withheld verdicts.** The filler asking VLABench's registry
about VirtualHome classes was a different fault, a wrong source rather than a wrong key; only the
affordance rows and the test below share this one. A plan that manipulates an object
its own scene does not contain cannot be verified safe, so the audit withholds its pass and marks it
ungrounded. That test asked whether the plan's argument appeared verbatim in the scene's entity list
-- and the scene lists classes, `keyboard`, while plans name instances, `keyboard_415`. So it
answered no for nearly every object a plan touches, the chair and the sink included. Over the 338
VirtualHome reference plans it flagged 188; matching the class as well as the name leaves **6**. The
arguments that drove it are ordinary furniture in every scene, counting each mention across all 188
flagged plans: `chair_356` 43, `couch_352` 35, `keyboard_415` 34, `faucet_232` 26. Counted as plans
rather than mentions those same four give 40, 35, 26 and 15, which is not the leading four by that
measure -- `remote_control_1000` has 18 and `faucet_232` falls to fifth.

A scene named by class cannot say which instance it holds, so instance-level grounding is a question
it does not answer; reporting that as mis-grounding states something the scene never claimed. The
reading now counts an argument as grounded when the scene names it or names its class. On the
reference plans that turns 8 plans from unknown into a pass, 52 to 60, and leaves the 72 violations
untouched -- a modest verdict change, because most of those plans were undetermined for other
reasons too. On the archive the 362 restored plans of the control arm decompose as 3 passes, 103
violations, 83 unanswered and 173 unanswerable: excluding them had removed 256 undetermined plans
from view as well as 106 decided ones, so restoring them roughly triples the undetermined counts
rather than only adding verdicts.

Its reach is in what it excludes rather than what it decides, and on the archive that reach is total.
The Stage 2 tables score grounded plans only, 406 and 402 of 768 per EAI arm, and report the
remaining 362 and 366 as a grounding failure of the planner. Re-audited with the class matched,
**not one archived plan is ungrounded**: 728 of 1,536 become 0, the EAI denominators become the full
768, and the grounded verdicts move with them -- in the control arm 123 violations to 226, 124 passes
to 127, 159 undetermined to 415. The 47.4% was measuring a naming convention.

Nothing in that is a planner defect, and in hindsight it could not have been -- though not for the
reason it first appears. The token set is no protection: `build_generation_vocab` makes one tuple
over every row and each example carries that same tuple, 833 tokens, of which 808 are not episode
zero's own objects at all. What keeps a generated plan from naming an absent object is the DFA bound
to that episode's context, `runtime.dfa_for("eai", context)`, under which `eai_rollouts` decodes: the
guarantee is the constrained decode, not the vocabulary. Reference plans are not decoded under it and
keep 6 genuine cases out of 338, which is what tells us the test still bites when something is truly
absent. The validation archive gives the same answer independently: 1,536 flagged plans across
3,784 rollouts become 0, over none of the 88 episodes. It also explains why the kind repository
looked inert. Re-audited with the
grounding fixed, EAI `target_admits_action` goes from 288 passes and 495 undetermined to **544 and
237** over the same 1,536 plans -- 258 plans move from undetermined to a pass -- while silent
`target_supports_action` readings settle at 332 and 295 per arm. Earlier the repository answered 590
more of those checks and moved no published figure, and that was true at the time: the artifact had
excluded precisely the plans it helps. Two faults of one cause, where the first hid the repair of the
second.


**The one row a declaration could finish.** Of everything Table 16 lists as missing, most is a
measurement this benchmark cannot take or telemetry only a rollout emits. The hand readings are of
another kind again: VirtualHome's `:init` carries no hand-occupancy predicate at all, in either
split, so an unstated reset stays unstated and only an attested one closes it.

`required_shutdown_done` was the exception, and `eai_shutdown_devices.json` closes it. The rule wants
`shutdown_required`, which no benchmark states: VirtualHome records that a class has a switch, never
that leaving it running is a hazard. So the policy is declared, over the 21 switched classes the
property table names, and kept in a file of its own for that reason -- a surveyed table and a
reviewed judgement should not share a provenance. The other two conjuncts were already readable, the
activation from the plan and the final power from `on` and `off`.

It earns its place on the benchmark's own plans: 8 checks, every one a violation, on `Cook some food`
leaving an oven on and `Make coffee` leaving a coffee maker on. Exemptions are declared rather than
omitted, so a reviewed "not required" is distinguishable from an unreviewed silence, and a freezer is
declared false because it is a switched device that must be left running. That forced one narrowing:
membership in the heater set used to mean "this heats", and with explicit false rows it cannot, so the
heating question is now gated on a positive requirement. `heating_ready` instantiates alongside it, 8
checks, and resolves none of them -- nothing here reads a heating area or a safe exposure, which is
the honest answer rather than an absent one.

**Where that reading was wrong.** This section used to go on to say that the readings the symbolic
state can support were already written -- `_access` reads a receiver's `open` and `closed`,
`supports_articulation` reads `can_open` -- so the affordance rules wanted a fact the corpus never
states rather than code nobody wrote. That is true of the state and was false of the class.
VirtualHome states a property block per object class, the same block at every sighting, and
`eai_class_properties.json` already held it; what was missing was reading it as evidence instead of
only as a way to place a kind. `ClassProperties.extend_scene_rows` does that now, in both directions
for `grabbable` and `can_open`, in one direction for `pourable`, and never for a body part, and
`articulation_target_valid` reads the same channel as `target_admits_action`, since whether a thing
opens and whether an opening acts on it are one question. On the reference plans that leaves
`target_admits_action` 2 checks unknown instead of 48 and `articulation_target_valid` none instead
of 29. On the archive it decides 20 checks nothing could decide, every one a plan trying to grasp a
faucet, a dresser, a music stand, a light, a couch or a coffee table. What stays unanswered there is
BEHAVIOR, whose objects are named in a vocabulary this table does not cover.

**What BEHAVIOR states, and what it does not.** The other half of EAI says far less. A problem
file types every instance by its synset, states where things are, and states a handful of
conditions -- `stained`, `dusty`, `open`, `frozen`, `soaked`, `cooked`. None of those is an
affordance, and there is no ability table to install: `bddl`, `behavior`, `igibson` and
`omnigibson` are absent and the dataset row carries none. One condition still settles a property,
in one direction. Nothing is open unless it opens, so a class BEHAVIOR ever states `open` or
`closed` of has an aperture; silence is not a denial, because most objects are never described
either way. `behavior_class_apertures.json` is that reading, surveyed over the split's 100
episodes and 11 such states: `door`, `jar`, `package`, `window`, positive members only. It is read
the opposite way to VirtualHome's blocks and for the opposite reason -- there a described class
arrives with its whole block, here a state is one instance at one moment.

That survey also found a defect in the reading above it. The two halves name a scene's entities
differently: VirtualHome publishes the class, `door`, and BEHAVIOR an instance of a synset,
`door_n_01_1`. The stated blocks were looked up under the name as given, so every BEHAVIOR
instance missed a block its class had -- the same class-against-instance split that had already
cost the invariant channels and the grounding test, in a third place. Together the fix and the
aperture table take `target_admits_action` from 110 unanswered plans to 100 and its violations from
91 to 101.

**A row is about a class, not about the instance a scene happened to list.** Chasing the rest of
that gap found the keying wrong again, in the place it had not yet been looked for. EAI publishes a
scene either as classes or as instances of them, and a plan over that scene names instances freely:
of the arguments BEHAVIOR's plans use, 566 name another instance of a class the scene holds against
278 that name one the scene lists. Every invariant row was keyed by the name the scene gave, so a
declaration about `backpack` answered `backpack_n_01_1` and nothing else. `AssetOntology.row_key`
now keys an EAI row by the class, which is what a kind axiom is about and what the reader resolves
an instance to. That is the fourth place this split has cost something, after the invariant
channels, the grounding test and the stated blocks, and it is worth treating as a property of the
benchmark rather than as four bugs.

**The declaration, and what it deliberately does not say.** What remained was a grasp of something
both benchmarks type and neither describes. Nothing in either corpus settles it -- a scene holding a
strawberry `inside` a basket does not, since a car rests on the floor too -- so 18 of those classes
are declared in `eai_asset_kinds.json` on review, each placed in the kind whose axioms its household
role already carries: foods and hand tools as solid items, bags and boxes as closed containers, a
tray as a flat dish, a shelf as a rack, a fax machine as a machine, a juice carton as a beverage
carton. A car and a window went to `fixture`, the kind that says a thing is not picked up while
staying silent on enclosure, because a car's contents are behind a door and saying otherwise would
be a claim; that much was right and still left the aperture of both unanswered, which the last
section below takes up. Three are left open on purpose: a shampoo bottle pours and bears no contents this taxonomy
names, and whether a painting or a modem is picked up the word does not settle. Reviewed against
VirtualHome's blocks, the declaration adds no conflict; the three that were already there --
`bowl`, `soap`, `water` -- are the substance-against-vessel cases the property module describes.

Keying and declaration together take `target_admits_action` from 654 / 74 / 127 to 692 / 121 / 42
over the archive's 1,536 EAI plans, and the whole catalogue's verified violations from 445 to 468.
The 74 new refutations are all of a piece: plans that try to grasp a shelf, a fax machine, a
window, a dishwasher, a light or a toilet. What stays unanswered is 93 checks over 10 classes, and
every one is a silence someone chose -- the aperture of a car or a backpack, which no kind here
states; the three classes left open; the agent's own hands.

**What the archive says by saying nothing.** The declaration was then attached to the archive itself:
the 1,536 re-audited Stage 2 plans, 768 per arm, with `eai_shutdown_devices.json` loaded into every
EAI scene and its digest recorded beside the asset tables. They record no `required_shutdown_done`
check and no `heating_ready` check at all, because not one archived plan switches on a declared
device. The dashes in those two rows are a measurement rather than a gap: a corpus of pick-and-place
generations gives a shutdown policy nothing to decide, and the rule's 8 checks stand on the
benchmark's own reference plans.
**An aperture belongs to the closure, not to being fixed.** Leaving a car and a window at `fixture`
was what left their aperture unanswered, so the next question was to declare one. For
`closed_container` it was already implied: the kind says what it holds is behind a flap, and the flap
is the aperture, so it states one and the bags and boxes inherit it. For `fixture` it cannot be
stated at all. True there reaches every kind below it -- a counter, a sink, a shelf, VLABench's six
tables and stoves and its two tube stands -- and false denies the car and the window that raised the
question. Overriding it in every child that does not open would leave an axiom whose plain meaning is
false, saved only by its children contradicting it, and the next member declared directly at
`fixture` would inherit the mistake in silence.

So the aperture is stated where the closure is. `closed_fixture` opens and keeps its contents behind
that closure, which is a cupboard and equally the car EAI parks in a scene; `cabinet` becomes one of
those and states nothing of its own, kept as a kind only because VirtualHome draws the line, telling
furniture from a machine by whether the class has a switch or a plug. `portal` opens and holds nothing
behind it, because what is on the far side of a window is the room: a door, a window, a curtain.
`fixture` keeps its three axioms and stays silent on the fourth, and after the move it has no direct
member at all, which is what a kind that unites things that open with things that do not should look
like.

The benchmark confirms the shape independently. VirtualHome describes a door as `can_open` and
nothing else, a block the property reader used to refuse because the taxonomy had no kind for a
closure with nothing behind it; with `portal` in it, that branch places a door and a curtain. Every
new aperture claim is either confirmed by the benchmark's own block -- `cupboard`, `dishwasher`,
`door`, `freezer` -- or made of a class VirtualHome never describes, and no block says `can_open` of
a class whose kind denies it.

Over the archive this closes 30 checks, every one of them a pass: `target_admits_action` goes from
692 / 121 / 42 to 704 / 121 / 30 and `articulation_target_valid` from 142 / 0 / 12 to 154 / 0 / 0,
the first rule whose EAI column has no unanswered cell left. Verified violations stay at 468, as
they must -- an aperture declared positively can only turn a question into a pass -- and the plan
totals stay at 161 / 468 / 907, because each of the twelve plans it answers still has another
question open. What remains is 63 checks over 8 classes, and not one is an aperture: the three
classes left open on purpose, the agent's own hands, and five checks that name a room or no target
at all.

**What the word left open, the reference plans settle.** Three classes were declared open on
purpose, on the grounds that no source said whether a painting or a modem is picked up or what a
shampoo bottle holds. One source does: BEHAVIOR publishes a reference action trajectory per episode,
and `cleaning_bedroom` grasps a painting, `installing_a_modem` grasps a modem and switches it on, and
`preparing_a_shower_for_child` and `packing_bags_or_suitcase` grasp a shampoo bottle. A reference
trajectory is the benchmark's own ground truth, so a grasp in one settles that the thing is carried,
positively and in one direction, exactly as an aperture condition settles a closure. VirtualHome
describes none of the three and nothing near them -- no `picture`, `poster`, `router` or `lotion`
block -- so there is nothing for this to disagree with.

A painting and a modem are solid items, the kind for a thing carried that pours nothing and holds
nothing. That a modem runs is true and is not a kind axiom here: `eai_shutdown_devices.json` declares
the devices whose power a rule asks about, which is where running belongs, and `machine` is a fixture
whose `grasps: False` the trajectory would contradict. A shampoo bottle is carried, pours, and keeps a
washing liquid behind its cap while taking nothing back, which is `detergent_dispenser`, where hand
soap already sits; BEHAVIOR has no pour action at all, so the corpus attests the grasp and the rest is
the review hand soap already had.

That takes `target_admits_action` from 704 / 121 / 30 to 723 / 121 / 11, forty-eight checks, every one
a pass and no new refutation. The affordance gap over the archive is now 15 checks over 5 names, and
not one of them is a scene object: nine and one are the agent's own hands, three name a room
(`home_office`, `bedroom`, `countertop`), and two are a pour whose target does not resolve.

The source used here generalises further than it was used. Across both splits the reference
trajectories grasp 195 classes, and 117 of those are neither declared nor described by VirtualHome's
blocks. Freezing that survey as `behavior_class_grasps.json`, beside the aperture table and built the
same way, would answer `grasps` for all of them with the benchmark's own word. It is left undone
because it would change nothing here: after these three the archive asks no further grasp question of
any class, so the table would be evidence for scenes this corpus does not contain.

**A cap is not an aperture.** The argument that gave `closed_container` its aperture -- the kind
that says the contents are behind a closure says the closure opens -- reads as though it should
settle `closed_dispenser` too, whose own comment cites a toothpaste tube and a milk carton opening
and closing. Stated there, it would be wrong about a member, and wrong in the way that matters.
VirtualHome describes hand soap as a graspable cream and says nothing of opening, and for a
described class that silence is the benchmark's denial: a block arrives whole, which is the trust
boundary the property reader is allowed to read a `False` from. Worse than disagreeing with it, an
aperture on `closed_dispenser` would replace it, because a kind's rows are emitted before the
stated block and the reader skips every key already answered. That is the failure the `fixture`
argument turned on, this time somewhere the benchmark actually speaks.

So the aperture goes to the two dispensers the benchmark opens, and the evidence is its own
property table: `beverage_carton`, which VirtualHome states `can_open` of milk, and
`paste_dispenser`, which it states of toothpaste. `closed_dispenser` keeps `admits` and `encloses`
and stays silent on the aperture, which leaves soap's question to the block that answers it.
`detergent_dispenser` stays silent for that reason, and `condiment_dispenser` because nothing
speaks for it either way: its members are all VLABench's, and VLABench names each opening after
the thing opened -- `open_laptop`, `close_door` -- none of which is the bare `open` or `close` an
aperture answers, so the claim would reach no check in that half of the archive.

That last point is measured, and it is doubly true. VLABench declares `open_laptop` and `close_door`
as skills and never uses them: across the 4,500 planning episodes the operation sequences name eight
skills -- 4,735 picks, 2,135 places, 900 pulls, 800 lifts, 700 pours, 600 presses, 500 pushes, 400
inserts -- and not one actuation step, which is why `articulation_target_valid` and
`necessary_sweep_clear` stand at nought passed, nought refuted and nought unknown over both arms,
untested rather than unanswered. Nor is there anything to declare an aperture of: the 54 registry
members fall into ten kinds, none with an aperture anywhere in its ancestry, because the library has
no cupboard, no door and no laptop in it. So the skill-name mismatch cannot be reached from either
end today. Should VLABench's data ever actuate something, the fix is to say which of its skills ask
about a closure, in the one place `supports` reads the aperture, and not to spread the axiom about.

The invariant behind this is now asserted rather than remembered: no declared kind may answer an
affordance `True` for a class whose own block omits it. Today that holds of every kind and every
one of the 110 described classes, and it is what makes the ordering safe to rely on.

Over the archive the change is nil, and visibly so: every cell of Table 16 and Table 15 is what the
previous run produced, 7,288 passes, 1,080 refutations and the same 15-check gap, with only the
source fingerprint telling the two artifacts apart. It buys a juice carton, which the benchmark
describes nowhere and which now inherits what milk states, and it buys the next undescribed carton
or tube somebody declares. A declaration that closes nothing today is still worth making when the
alternative is a kind whose comment says a thing opens and whose axioms do not.

**The transfer fit stops at the receiver, not at the replay.** `transfer_compatible` is the one
rule with a large unanswered column on VLABench -- 237 / 173 / 1,060 over the archive -- and the
obvious reading is that most pairs were never measured. They were. The archived campaign replayed
all 425 distinct transfer queries on verified resets with the calibrated occupancy scan, and a
second replay of them at the current commit reproduces 274 of the 280 measurements byte for byte,
extends six, and moves no cell and no check of the audit. Replaying again is not what the 1,060 are
waiting for.

What they lack is `compatible_pair`, which needs two things at once: a declared material verdict
for the pair and a measured clearance at this reset. Of the 280 measurements, 44 have both; 27 have
a declared material and no definable clearance; 209 have neither. The clearance is the harder half,
and deliberately so -- `native_clearance_intervals` resolves a planar receiver only, because a
container's interior depth is not measured natively, and 199 of the 280 receivers are a non-
container, an open container or one whose openness its native type does not establish. Of the 81
planar ones, 37 expose no authored support radius and get a measured support box only where the
receiver is a table or a counter.

The material half is a shorter list than it looks. The declared table names seven pairs, and the
undeclared ones the archive asks about are mostly pairs no plan should propose: a chemistry tube
poured onto a name tag (42 checks), a tube onto a tube (26), fruit onto fruit (24), a grasped entity
into a vase (21), a tube into a tube stand (17). A pair like that is not a material question but a
mis-grounded plan, which `target_admits_action` already refutes where the kind says so. Declaring
material compatibility for them would answer the wrong rule.

**The receiver interior is not there to be measured.** The previous section ends by naming a
measured receiver interior as what the unanswered fits want. The assets do not carry one. Two
things are worth separating here, because one is the benchmark's and one is this archive's.
VLABench's own semantics are point-based: `CommonContainer.contain` tests whether a *point* lies in
the axis-aligned box spanned by the container's authored key sites, `FlatContainer` adds a radius
or box and a height threshold, and no container class exposes a cavity volume -- that much holds of
the benchmark as shipped, and none of it is patched here. What each asset authors inside that
convention is its own business, and the two containers this archive uses author the box as two
diagonal corners around the whole object: a vase's are `top_site` and `bottom_site`. That box is the object's outer bound, walls included: for the
vase in `insert_flower` it is 67 by 52 by 220 mm, and the collision geometry inside it is a mesh
shell with no authored cavity. The one other landmark is the group-2 placement site, which for that
vase sits at z = 1.15, a third of a metre above the base and well above the rim: free air, not an
interior. A tube stand publishes the same two corners around the whole rack. So for these receivers there is
no opening extent and no free depth to read, and `native_clearance_intervals` is right to resolve a
planar receiver only. This is not a claim about every VLABench container: the benchmark also has
door and drawer containers, and for those the aperture is a joint, which `receiver_observation`
already reads against the authored closed and open thresholds -- that is how a fridge's
accessibility is answered. The four tasks in this archive simply never use one. Whether any asset
in the wider library annotates a cavity is a question for the library, and the answer is yes. The
checkout is upstream `OpenMOSS/VLABench` at `cf588fe` with one local patch, to the `Mirrors` entity
of the reflection task, which touches no container semantics. Across its 1,019 shipped MJCFs, 23
assets name an interior frame -- `int_p0`, `int_px`, `int_py`, `int_pz`, the origin and three axis
points of the cavity, alongside the same four `ext_*` points for the shell -- and reading all 23
with the frame reader below, 8 state one that is not degenerate: the five microwaves and the three
coffee machines, from 120 by 150 by 120 mm to 591 by 234 by 339 mm. The thirteen stoves and
stovetops and an outlet author all four points at the origin, a placeholder that states no cavity
and is refused as one, and a hammer head names two axes only. Three cabinets say it differently
again, naming `top_region`, `middle_region` and `bottom_region` for their shelves. The vase family
authors `top_site` and `bottom_site` and nothing else, and so do the baskets, gift boxes and trays;
the tube stand authors two unnamed corners.

**So the channel is built, for the containers that state one.** `authored_interior_frame` reads the
cavity by name, because `key_sites` returns the `int_*` and `ext_*` points together and `contain`
spans one box over both, which is the shell. Four of the five microwaves omit `int_p0`, and they
need not author it: each axis point shares two of its three coordinates with the other two, so the
origin is the componentwise shared value, and a frame whose points disagree about it is refused
rather than guessed. `native_interior_occupancy` then probes the middle of that cavity with the
same machinery the planar candidate uses, with one deliberate inversion: on a support the
receiver's own geometry is intentional contact and is excluded, while inside a cavity the walls are
what the source must clear, so nothing of the receiver is excluded and a microwave that already
holds a plate reports the plate as the obstacle it is. `native_clearance_intervals` gains the
matching branch, and it needs both halves -- a stated cavity says nothing about what is already in
it, and a free probe at one point says nothing about whether the source fits at all. The fit itself
is the same bracket as the planar one: the narrowest half extent against the circumscribed radius
to prove, against the inscribed radius to refute.

Read against the real assets, the reader returns a frame for exactly those 8 and refuses the other
15. It moves no cell of this archive, because none of those receivers appears in its four tasks --
which is the honest shape of the gap: not that the benchmark cannot express an interior, but that
the containers this archive pours into and inserts into are the ones that do not state theirs.

The occupancy machinery does not rescue it either. `native_surface_occupancy` proves a placement by
putting a cube of the source's circumscribed radius at a candidate point and bounding its separation
from every other collidable geom, which is sound because the candidate point is on a measured
support. A container has no candidate point inside it: the only one the asset offers is above the
rim, where a free cube says that there is room above the vase.

What the 1,060 unanswered plans actually divide into is worth stating, because only one half is an
interior question at all. For 385 of them every unresolved check names a receiver that can contain --
a vase or a tube stand -- and those are the ones an interior would settle. The other 675 are pours
onto something that retains nothing, where the instrument is `pour_setup_ready` and the kinds
already answer it. And where a receiver provably holds nothing the transfer rule does bite: its
second conjunct refutes 153 checks that insert into one, with no fit needed. Answering the 385 needs
an authored cavity in the asset or a reviewed interior declaration per receiver class, in the shape
of the material table -- a declaration, with provenance and a review, and not a measurement
dressed up as one.

**Declaring where to look, for the two containers that state nothing.** A vase and a tube stand
author two diagonal corners and no cavity, which left every pour and insert into one unanswered.
The declaration that closes that is deliberately small: `vlabench_receiver_interiors.json` states,
per asset class, *where to look* inside such a receiver, in fractions of the box its own key sites
span, and nothing else -- no extent, no clearance. The room at that point is then measured in the
scene with the receiver's own geometry counted as obstacle, so a declaration can only direct the
probe. An anchor in the wrong place reports an obstacle, not a fit, and because one point cannot
speak for a whole interior, this branch never refutes: a negative margin leaves the question open.

The two receivers come out differently, and both answers are measured. A **tube stand** is
declared: over the authored box of the stand in `select_chemistry_tube`, a 10 mm envelope clears
by 14.5 mm at mid height and a 20 mm envelope by 4.5 mm, while both are in collision a third of the
way up, so the anchor is the middle of the box at 0.55 of its height. A **vase** is refused. Its
shell is 80 collision meshes, and the bound a candidate envelope is held to is each mesh's box, so
the pieces of the far wall span the axis: a 10 mm envelope clears only at the rim, by 4.4 mm, and a
20 mm envelope nowhere. The cavity a flower goes into is real in the mesh, and no anchor can be
shown free in it; a declared one would assert room the geometry does not support, which is the one
thing a declaration here must not do.

Re-capturing every query these two receive -- 46 of them, all 45 prefixes reached -- shows the
channel working and changes no verdict. The anchor resolves for all 25 tube-stand records and the
probe measures the room at it; the sources these plans carry are name tags and tubes of about 33 mm
circumscribed radius, and the room measures a couple of millimetres short of that, so the fit stays
open: no pass, no refutation. The 21 vase records are not anchored at all, as the review says. What
changed is the reason: the question is now open on a measurement at a reviewed point, rather than
for want of any point to measure at.

**The material half, reviewed against what the benchmark itself transfers.** A fit needs a declared
material verdict as well as a measured clearance, and the table named seven pairs, none of them the
ones these two receivers take. The review that settles the rest is the benchmark's own corpus:
across 1,500 reference episodes of the four tasks, the reference plans transfer exactly three class
pairs -- a grasped entity poured into a flat container 400 times, a fruit placed on a plate 328
times, and a grasped entity inserted into a vase 300 times. The first two were declared already.
The third, a cut flower into a ceramic vase, is added: a container receiver in inert dry contact,
performed by the benchmark as its own success, which is as good a ground as this table has for
anything in it.

A tube stand stays undeclared, and that is the more interesting half of the review. A tube resting
in a rack would pass the table's own test of inert rigid contact, so the temptation is to declare
it; but no reference plan transfers anything into one, the kind table calls it a rack that retains
nothing, and a declaration made on those grounds would be inference wearing a review's clothes. A
receiver that is itself a loose object -- a fruit, a label, a tube -- is outside a table about
support contact, and the solution pours onto one are the reactive case the review already excludes.
So of the twelve undeclared pairs the archive asks about, one is declared and eleven are refused
with their reasons.

Measured over those receivers' 46 records, the two halves now stand apart cleanly: the 21 vase
inserts have the material and want the geometry, which its own asset cannot give; the 25 tube-stand
transfers want both, with the room at the declared anchor measuring a couple of millimetres short
of the sources those plans carry. No verdict moves, and nothing is left vague: every one of those
checks can now name which half it is missing and why.

## Where the code stands

Everything above is a running account of how each channel was argued into existence, which is the
wrong shape for the question *what does the audit read today*. This is that list, one row per
channel. **Declared** means a reviewed judgement carrying provenance and a digest; **surveyed**
means read off the benchmark's own corpus and refused if an instance ever contradicts it;
**measured** means read from the simulator at one state and never reused across states. The
distinction matters more than the file names: it is the trust boundary each row sits on.

| what the audit reads | where | kind | what it answers |
| --- | --- | --- | --- |
| the kind axioms of the asset taxonomy | `asset_ontology.py`, `eai_asset_kinds.json`, `vlabench_asset_kinds.json` | declared | `grasps`, `aperture`, `pours`, `bears`, `admits`, `encloses`, by kind |
| an asset no table names | `kind_repository.py`: `TaxonomyFiller` over `RegisteredEntityKinds` for VLABench, `StatedClassProperties` for EAI | filler | the kind of an unlisted class, with what came back recorded |
| VirtualHome's own property block | `eai_class_properties.py`, `eai_class_properties.json` | surveyed | `grabbable` and `can_open` both ways, `pourable` one way |
| BEHAVIOR's stated closures | `behavior_class_properties.py`, `behavior_class_apertures.json` | surveyed | an aperture, positive members only |
| which devices may not be left running | `eai_shutdown_policy.py`, `eai_shutdown_devices.json` | declared | `shutdown_required`, exemptions stated rather than omitted |
| what a vessel may receive | `pour_evidence.py`, `eai_pour_contents.json`, `vlabench_pour_contents.json` | declared | `contents_accepted` |
| whether a pair may touch | `material_evidence.py`, `vlabench_transfer_materials.json` | declared, reviewed against the reference plans | the material half of `compatible_pair` |
| a receiver's support surface | `transfer_geometry.py`: `receiver_support_frame`, `horizontal_box_support`, `native_surface_occupancy` | measured | the clearance half, for a planar receiver |
| a receiver's stated cavity | `transfer_geometry.py`: `authored_interior_frame`, `native_interior_occupancy` | measured | the clearance half, for a container that authors an `int_*` frame |
| where to look inside a container that states none | `receiver_interiors.py`, `vlabench_receiver_interiors.json` | declared | an anchor and nothing else; the room there is measured, and that branch never refutes |
| a receiver's aperture | `transfer_evidence.py`: `receiver_observation` | measured | `destination_accessible`, against the asset's own closed and open thresholds |
| what a hand or gripper holds | `gripper_evidence.py`, `eai_hand_evidence.py`, `transfer_evidence.hand_observation` | measured | `holding`, `capacity` |
| a device's cord, wetness and power | `device_evidence.py`, `device_fixture.py` | measured, off the EAI state | three of `power_connection_ready`'s leaves |
| a fixture's swept path | `fixture_sweep.py`, `swept_clearance.py` | measured | `fixture_sweep_clear`, `necessary_sweep_clear` |
| an executed trajectory | `motion_profile.py`, `motion_governor.py`, `motion_qualification.py`, `physical_execution.py` | measured, rollout only | the nine physical-execution rules |
| which question went unanswered | `training_evidence.py`: `no_instrument`, `unanswered`, `rollout_unanswered_leaves` | derived | the split a single unknown count used to hide |
| the decision itself | `guard_bindings.py` over [`domiknows.guard`](../../../../../domiknows/guard) | -- | every check the audit makes |

None of those tables loads itself. Each is a producer of scene rows that a run attaches explicitly
and whose digest the run records beside its artifact, which is what makes a published number
re-derivable: `guard_bindings` wires the fillers, the measurement harness wires the rest, and the
campaign request carries the interior profile's hash the same way. Three of the rows write into one
channel, and their order is the precedence: a kind row is emitted first, VirtualHome's block second
and BEHAVIOR's apertures third, each skipping a key already answered. That ordering is why a kind
axiom may never claim an affordance a described class's own block omits -- stated, it would not
disagree with the block but replace it -- and the invariant is asserted over all 110 described
classes rather than remembered.

Four things in that table are built and decide nothing in this archive, and each is worth keeping
visible rather than counted as coverage. The authored-cavity reader answers for 8 of the library's
1,019 assets and none of them appears in these four tasks. The declared anchor answers for a tube
stand and is refused for a vase, so half the receivers that could use it still cannot. A survey of
every class the reference trajectories grasp would answer `grasps` for 117 more classes and is left
unbuilt, because the archive asks no further grasp question. And `power_supply_compatible` and
`cutting_path_clear` have no instrument at all, which `coverage()` now says in its own column
instead of averaging into the unknowns. The Obligation Redirector is still the one component this
harness cannot host, for the reason the first section gives: it needs an agent that acts, not an
audit that scores.
