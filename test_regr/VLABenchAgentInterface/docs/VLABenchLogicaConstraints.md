# VLABench logical constraints

**2026-11-03 update:** the former single grammar formula `plan_skill_patterns_and_arguments` is now four
formulas over the same `plan_progress` positions: `plan_progress_positions`, `plan_operation_arguments`,
`plan_pattern_steps` and `plan_only_completed_subtasks_end`. Each can be deactivated alone and together they
accept the same language. The grammar has eight formulas (one `atLeastAL`, four `ifL`, two `atMostAL`, one
`andL`); the counts in this document include them (grammar + world 43, and the official causal setting
enables 8 + 3). See [Grammar rule families](#grammar-rule-families-eight-logical-constraints).

**2026-11-07 update:** the official constraints name no kind of object or benchmark topic. `named_card_face` is now
`chosen_has_requested_property`, over the concepts `property_requested` and `shows_property`; card vocabulary is one
observation source (`official/card_observations.py`). Image perception grounds `scene_ids_bound_targets` from its
largest visible tag instead of `observation_supported_references`, which requires a complete set; in the world graph
`official__observation_supported_references` is replaced by `official__scene_ids_bound_targets`. Formula counts are
unchanged.

**2026-10-30 update:** the [official protocol with image perception](IMAGE_PERCEPTION.md#official-protocol)
adds `official/selection_graph.py`: nine formulas (`ordinal_rank_1` .. `ordinal_rank_8`, `chosen_has_requested_property`)
grounded by perceived boxes and readings. See
[Official selection knowledge](#official-selection-knowledge-9-logical-constraints).

**2026-10-29 update:** [Syntax and visibility](SYNTAX_AND_VISIBILITY.md) strengthens
the existing schema formula and adds `observation_supported_references` to the
world scene group and the native decoding graph. The visibility rule requires explicit observation support.

The current implementation uses **134 declarations across profiles**. The five shared rule families replace 151 declarations with 22. This document covers both meanings of a constraint class: the DomiKnowS operator class and the named knowledge/rule family built from those operators. It complements [KNOWLEDGE_ABLATION.md](KNOWLEDGE_ABLATION.md); its counts describe declarations, not new ablation scores.

## Scope and counting

The baseline is one standalone `build_vlabench_world_graph(knowledge_level="task")` and one `create_planner_generation_graph(world)` with the default task tables, no excluded tasks or custom constraint builders, 64 entity pointers, `max_operations=12`, and no request-specific language override. Grammar/world counts refer to that build. The detailed tables cover 92 rules, including the five original episode rules. The full inventory of **134 declarations** also counts the episode visibility check, two official world rules, nine selection rules, four articulation rules, eleven poker rules and fifteen research rules.

A **logical constraint** is one complete declared formula enforced as a rule. For example, `ifL(A, andL(B, C))` counts as **one logical constraint**. Operators within that formula are not counted separately. Concept calls, relation declarations, DFA states, auxiliary progress concepts, input facts, and decoder transitions do not add logical constraints.

A **grounded instance** evaluates a logical constraint for a token, operation, transition, or requirement node. Its count depends on the plan and observations; a logical constraint declared once can be evaluated many times.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 48%;">
    <col style="width: 16%;">
    <col style="width: 36%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="48%" style="width: 48%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Declaration group</th>
      <th scope="col" width="16%" style="width: 16%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th>
      <th scope="col" width="36%" style="width: 36%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">First active level</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Generation grammar</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">8</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grammar</code></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Causal (id-only) DFA rules</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">3 (separate official-protocol graph)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">causal</code>, standard protocol only</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Complex task knowledge (cook, books, chemistry, hammer)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">26 (separate complex graph, relayed into the grounded families)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task</code>, with the task group</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Physics knowledge (QA answer selection)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">15 (separate physics graph, relayed into <code style="white-space: normal; overflow-wrap: anywhere;">grounded__affordance</code>)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task</code>, with the task group</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Episode decoding knowledge</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">5 (separate decoding graph)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--press-question</code>, <code style="white-space: normal; overflow-wrap: anywhere;">--scene-ids</code>, <code style="white-space: normal; overflow-wrap: anywhere;">--pattern-first</code>; instruction object candidates of the internal frozen-VLM DFA</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Causal world knowledge</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">3</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">causal</code></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Generic world knowledge</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">9</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">generic</code></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Scene world knowledge</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">7</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">scene</code></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Task world knowledge</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">16</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task</code></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>World subtotal</strong></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>35</strong></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">All groups at <code style="white-space: normal; overflow-wrap: anywhere;">task</code></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>Grammar + world total</strong></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>43</strong></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">All groups at <code style="white-space: normal; overflow-wrap: anywhere;">task</code></td>
    </tr>
  <tr><td style="padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>Inventory across both paths</strong></td><td style="padding: 0.55em 0.65em;"><strong>92</strong></td><td style="padding: 0.55em 0.65em; overflow-wrap: anywhere;">43 grammar/world + 15 physics + 26 complex + 3 official causal + 5 episode decoding declarations; not one active setting</td></tr>
</tbody>
</table>

The task subtotal is **4 request constraints + 2 default sequence/completion constraints + 2 complex-task obligation constraints + 8 grounded-family constraints = 16**. All 35 world constraints active at the task level use `ifL` as the outermost operator.

## Ablation levels

The grammar/world levels are cumulative. The official-protocol `causal` row is a separate decoding path. Inactive world constraints still exist in the graph; the table counts only enabled logical constraints. The official native grammar is the eight `graph.py` grammar formulas compiled for the benchmark profile vocabulary, so `causal` enables 8 + 3 (the snapshot rows below predate this and count 3).

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 12%;">
    <col style="width: 13%;">
    <col style="width: 9%;">
    <col style="width: 32%;">
    <col style="width: 34%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="12%" style="width: 12%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Evaluation setting</th>
      <th scope="col" width="13%" style="width: 13%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Active groups</th>
      <th scope="col" width="9%" style="width: 9%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Active logical constraints</th>
      <th scope="col" width="32%" style="width: 32%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">New knowledge and change from the preceding setting</th>
      <th scope="col" width="34%" style="width: 34%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example of its effect on constraint enforcement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">no DFA</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">None</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar and world enforcement bypassed.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">No logical constraint prevents an incomplete subtask or an invalid argument sequence.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">no DFA, end withheld</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">None</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A decoder policy blocks the first end label; no logical constraint is added.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">An immediate empty output is blocked by the decoder policy; later labels still have no grammar or world enforcement.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grammar</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">8</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Enable eight grammar constraints: boundaries, budgets, progress positions, operation arguments, pattern steps, and subtask completion. No task identity is supplied.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">pick, place</code> may complete a subtask; EOS after an incomplete <code style="white-space: normal; overflow-wrap: anywhere;">pick</code> subtask is rejected.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">causal</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar + causal</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">11 (graph DFA and official DFA: 8 grammar + 3 causal)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">--knowledge causal</code> enables only the three id-level causal formulas: the world graph&#x27;s <code style="white-space: normal; overflow-wrap: anywhere;">causal</code> group (with the eight grammar constraints) for the Joint and internal graph decoders, or the official causal graph for <code style="white-space: normal; overflow-wrap: anywhere;">--protocol official</code>. No scene facts and no task identity are used.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">In a subtask that picks 2, placing into 2 is refused, as by generic&#x27;s anti_self_placement; a later pick of an object that was already a destination is refused. Any id 0–63 remains allowed.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">generic</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar + causal + generic</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">20</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Enable 9 additional schema and domain constraints, including explicit subtask-start and completion checks.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A required subject must be supplied to <code style="white-space: normal; overflow-wrap: anywhere;">pick</code>; placing an object into itself violates <code style="white-space: normal; overflow-wrap: anywhere;">anti_self_placement</code>.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">scene</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar + causal + generic + scene</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">27</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Enable seven additional constraints using scene observations.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">If a target is classified as a static fixture, the existing <code style="white-space: normal; overflow-wrap: anywhere;">pick_excludes_static_fixtures</code> formula rejects picking it.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task</code>, <code style="white-space: normal; overflow-wrap: anywhere;">--task-identity predicted</code> (alias <code style="white-space: normal; overflow-wrap: anywhere;">learned</code>)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar + all world groups + physics + complex</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">84</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Enable 16 additional task/grounded constraints. A classifier&#x27;s predicted task sets task-concept values; supplied requirements provide further facts. The formulas are predefined, not learned by this classifier.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Predicting <code style="white-space: normal; overflow-wrap: anywhere;">select_fruit</code> makes its task concept true. Its sequence constraint requires <code style="white-space: normal; overflow-wrap: anywhere;">place</code> at operation index 1, and its completion constraint prevents stopping after index 0.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task</code>, <code style="white-space: normal; overflow-wrap: anywhere;">--task-identity oracle</code> (default)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar + all world groups + physics + complex</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">84</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">No additional constraints. Use the episode task identity instead of the predicted identity; this can change which task-guarded formulas apply.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">If the classifier predicted <code style="white-space: normal; overflow-wrap: anywhere;">select_chemistry_tube</code> but the episode task is <code style="white-space: normal; overflow-wrap: anywhere;">select_fruit</code>, the applicable sequence changes from <code style="white-space: normal; overflow-wrap: anywhere;">pick, lift</code> to <code style="white-space: normal; overflow-wrap: anywhere;">pick, place</code>. If the prediction was correct, this identity change has no effect.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task</code>, oracle, <code style="white-space: normal; overflow-wrap: anywhere;">--observation-mode metadata-assisted</code> (alias <code style="white-space: normal; overflow-wrap: anywhere;">metadata</code>)</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar + all world groups + physics + complex</td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">84</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">No additional constraints. Supply metadata-assisted property observations to the existing formulas.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">For a requested highest-density choice, supplied density comparisons can make candidate A satisfy the selection requirement and candidate B fail it. The existing <code style="white-space: normal; overflow-wrap: anywhere;">grounded__affordance</code> constraint then rejects B.</td>
    </tr>
  </tbody>
</table>

The levels are cumulative: `causal` adds the three id-level causal formulas to the grammar, and every higher level keeps them. Under `--protocol official`, whose native JSON decoder (`NativePlanDFA`) runs on the same eight grammar constraints of `graph.py`, `causal` is the highest level that can be grounded and enforces the official causal graph instead. `--observation-mode metadata-assisted` introduces observations, not a further rule group. A task rule is guarded by task/interface/phase facts, so an active rule need not apply to every operation. Explicit requests are consulted starting at `task`.

The distinction is between **enabling a logical constraint** and **changing the facts evaluated by that constraint**. Moving from `scene` to `task` enables more constraints. Changing `--task-identity` (predicted or oracle) or `--observation-mode` retains the same formulas but can change their applicable cases and accepted plans through different concept values. More supplied knowledge therefore need not increase the constraint count.

For example, the task table binds the second skill of `select_fruit` to `place`. The shared sequence rule checks that choice and the completion rule requires the second operation to be the last. An explicit sequence overrides both defaults.

Activation is defined at [test_regr/VLABenchAgentInterface/knowledge/__init__.py:29](../knowledge/__init__.py#L29) and [test_regr/VLABenchAgentInterface/knowledge/__init__.py:48](../knowledge/__init__.py#L48). World logical constraint activation can be changed at [test_regr/VLABenchAgentInterface/world_graph.py:461](../world_graph.py#L461); recompile after changing it.

## DomiKnowS operator classes

Four operator classes are used as the outermost operator of complete logical constraints. Each declaration is classified once. “Task” means the world group first enabled at `task`. The causal column counts the world graph&#x27;s causal group (3) and the separate official-protocol causal graph (3); the episode column is the decoding graph of episode knowledge; the physics and complex columns are the physics and complex-task graphs; the inventory total includes all of them.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
<colgroup><col style="width: 12%;"><col style="width: 7%;"><col style="width: 7%;"><col style="width: 7%;"><col style="width: 7%;"><col style="width: 7%;"><col style="width: 7%;"><col style="width: 13%;"><col style="width: 7%;"><col style="width: 7%;"><col style="width: 19%;"></colgroup>
<thead><tr><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Class</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Generic</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Scene</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Task</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Causal</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Episode</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Physics</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Complex</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Inventory total</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Class definition</th></tr></thead>
<tbody>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>ifL</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">4</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">9</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">7</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">16</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">6</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">5</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">15</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">26</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">88</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/graph/logicalConstrain.py#L1331">logicalConstrain.py:1331</a></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>andL</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/graph/logicalConstrain.py#L1307">logicalConstrain.py:1307</a></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>atLeastAL</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/graph/logicalConstrain.py#L1528">logicalConstrain.py:1528</a></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>atMostAL</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">2</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">0</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">2</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/graph/logicalConstrain.py#L1527">logicalConstrain.py:1527</a></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>Total</strong></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">8</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">9</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">7</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">16</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">6</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">5</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">15</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">26</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>92</strong></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Across both decoding paths; not simultaneously enabled.</td></tr>
</tbody>
</table>

The grammar/world subtotal is **39 ifL + 1 andL + 1 atLeastAL + 2 atMostAL = 43** (3 of the ifL are the world causal group). The physics graph adds **15 ifL**, the complex-task graph **26 ifL**, the official causal graph **3 ifL** and the decoding graph **5 ifL**, giving **88 ifL + 1 andL + 1 atLeastAL + 2 atMostAL = 92**. Nested `orL` and `notL` do not add declarations.

`orL`, `notL`, and `exactL` are also used to express parts of these formulas. They do not create separately counted logical constraints in this inventory. The examples below explain all seven operators used in the formulas.

Examples below use the descriptive aliases explained under “Reading the formula examples.” They preserve the source concepts and use consistent logical variables.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 10%;">
    <col style="width: 44%;">
    <col style="width: 30%;">
    <col style="width: 16%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="10%" style="width: 10%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Class</th>
      <th scope="col" width="44%" style="width: 44%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Meaning and example</th>
      <th scope="col" width="30%" style="width: 30%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Where instantiated in VLABench</th>
      <th scope="col" width="16%" style="width: 16%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Ablation membership</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">ifL</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Implication: <code style="white-space: normal; overflow-wrap: anywhere;">ifL(pick(&#x27;x&#x27;), notL(entity_is_static_fixture(&#x27;x&#x27;)))</code>. A pick may not target a static fixture.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L240">test_regr/VLABenchAgentInterface/world_graph.py:240</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar, generic, scene, task</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">andL</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">All terms must hold: <code style="white-space: normal; overflow-wrap: anywhere;">andL(hand_capacity_is_positive(&#x27;r&#x27;), notL(andL(hand_state_known(&#x27;r&#x27;), object_is_held(&#x27;r&#x27;), notL(held_object_matches_subject(&#x27;r&#x27;)))))</code> is the capacity conclusion.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L67">domiknows/embodiedAgent/world.py:67</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar, generic, scene, task</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">orL</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At least one term holds: <code style="white-space: normal; overflow-wrap: anywhere;">orL(entity_is_button(&#x27;x&#x27;), container_is_button(&#x27;x&#x27;))</code> recognizes a button in either role.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L237">test_regr/VLABenchAgentInterface/world_graph.py:237</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar, generic, scene, task</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">notL</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Negation: <code style="white-space: normal; overflow-wrap: anywhere;">notL(target_previously_picked(&#x27;t&#x27;))</code> allows a new object in the repeated-pick formula.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L161">test_regr/VLABenchAgentInterface/world_graph.py:161</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar, generic, scene, task</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">exactL</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Local exact count: <code style="white-space: normal; overflow-wrap: anywhere;">exactL(*(skill_concept(&#x27;x&#x27;) for skill_concept in skill_concepts.values()), 1)</code> requires exactly one skill on this operation. The grammar also requires exactly one progress state per token.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L145">test_regr/VLABenchAgentInterface/world_graph.py:145</a>; <a href="../graph.py#L94">test_regr/VLABenchAgentInterface/graph.py:94</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar, generic</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">atLeastAL</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Accumulated lower bound: <code style="white-space: normal; overflow-wrap: anywhere;">atLeastAL(eos(&#x27;p&#x27;), 1)</code> requires at least one EOS across the sequence.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L170">test_regr/VLABenchAgentInterface/graph.py:170</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">atMostAL</code></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Accumulated upper bound: <code style="white-space: normal; overflow-wrap: anywhere;">atMostAL(notL(eos(&#x27;p&#x27;)), operation_limit * 5)</code> caps non-EOS tokens at 60 in the baseline.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L173">test_regr/VLABenchAgentInterface/graph.py:173</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grammar</td>
    </tr>
  </tbody>
</table>

The separate `causal` graph uses three `ifL` formulas, with nested `orL` and `notL`; the decoding graph uses five, with nested `andL`. `exactL` counts the alternatives at a bound position/operation; the `AL` operators accumulate across token positions.

### Reading the formula examples

Every complete formula is displayed on multiple lines with descriptive concept names. These names are readable aliases for the existing graph concepts; the source declarations and their meaning are unchanged. Formula snippets assume those aliases are bound to their source concepts and the graph context is open. They do not create additional logical constraints.

**Names outside quotes are Python references to concepts. Names inside quotes are logical variables.** For example, `operation('x')` means that logical variable `'x'` refers to an operation. Repeating `'x'` in `pick('x')` or `has_target_entity('x')` refers to that same operation. The examples use `'x'` for an operation, `'t'` for a transition or token-adjacency relation, `'p'` for a token position, `'s'` for a sequence-start relation, `'r'` for a grounded requirement, and `'episode'` for a plan. Each formula has its own variable scope.

The aliases correspond to source concepts as follows:

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup><col style="width: 28%;"><col style="width: 44%;"><col style="width: 28%;"></colgroup>
  <thead><tr><th scope="col" width="28%" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em;">Readable name</th><th scope="col" width="44%" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em;">Source binding</th><th scope="col" width="28%" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em;">Meaning</th></tr></thead>
  <tbody>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">operation; transition</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.operation; world.transition</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Operation and operation-transition concepts.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">pick; place; press; other skill names</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.skills[&quot;pick&quot;]; world.skills[&quot;place&quot;]; world.skills[&quot;press&quot;]; likewise for each skill</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The skill predicates of an operation.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">skill_concepts</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.skills</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">All nine skill concepts. A loop variable named skill_concept refers to one of them.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">has_target_entity; has_target_container; allowed_transition</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.has_target_entity; world.has_target_container; world.allowed_transition</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Role presence and subtask-language membership.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">entity_resolves; subject_equals_destination; other primitive fact names</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.facts[&quot;entity_resolves&quot;]; world.facts[&quot;subject_equals_destination&quot;]; likewise for each fact name</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Observed facts, rather than extra policy rules.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">task_select_fruit; interface_compact; interface_full</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.task_concepts.tasks[&quot;select_fruit&quot;]; world.task_concepts.interfaces[&quot;compact&quot;]; world.task_concepts.interfaces[&quot;full&quot;]</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Task identity and plan interface; other task names follow the same convention.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">choosing_skill; final_operation; explicit_sequence_supplied</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.task_concepts.at_skill_choice; world.task_concepts.is_final; world.task_concepts.explicit_sequence</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The phase and explicit-request guards.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">position_at_least_1; position_at_least_2; other thresholds</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.task_concepts.positions[1]; world.task_concepts.positions[2]; likewise for each threshold</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Zero-based operation index comparisons. Exact index 1 is AND(&gt;=1, NOT &gt;=2).</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">history_includes_pick; skill_history</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.task_concepts.history[&quot;pick&quot;]; world.task_concepts.history</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A particular skill in completed history, and the dictionary of all such concepts.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">requested_sequence_allows; requested_cycle_allows; requested_skill_requirements</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">For each skill name: world.task_concepts.requests[&quot;sequence_skill:&quot; + skill_name], [&quot;cycle_skill:&quot; + skill_name], or [&quot;required_skill:&quot; + skill_name]</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Dictionaries of request predicates, indexed by skill name.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">request_initial_target_known; request_target_matches; other request names</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.task_concepts.requests[&quot;initial_target_known&quot;]; world.task_concepts.requests[&quot;target_matches&quot;]; likewise for each request key</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Facts supplied by the explicit request.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination_required; holding_required; other requirement-family names</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.grounded_constraints.families[&quot;destination&quot;]; world.grounded_constraints.families[&quot;holding&quot;]; likewise for each family</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The type of a grounded requirement.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">observation_known; required_fact_holds</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.grounded_constraints.known; world.grounded_constraints.holds</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Whether the requirement is known and whether it is satisfied.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">operation_is_idempotent; hand_state_known; object_is_held; held_object_matches_subject</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.grounded_constraints.inputs[&quot;idempotent&quot;]; [&quot;hand_known&quot;]; [&quot;held_exists&quot;]; [&quot;held_matches_subject&quot;]</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Primitive observations used in the holding and capacity formulas.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">subject_unspecified; hand_capacity_known; hand_capacity_is_zero; hand_capacity_is_positive</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">world.grounded_constraints.inputs[&quot;subject_unspecified&quot;]; [&quot;capacity_known&quot;]; [&quot;capacity_zero&quot;]; [&quot;capacity_positive&quot;]</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The other primitive requirement observations.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">generation_context; eos; adjacent_tokens; sequence_start</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">generation_bundle.context; its token_value(plan_vocabulary.eos_token, variable); is_before_rel; sequence_start</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Generation concepts. eos is the predicate for the EOS token label.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">first_token_relation; second_token_relation; start_token_relation</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">generation_bundle.first_token; generation_bundle.second_token; generation_bundle.sequence_start_token</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Relation paths that bind the token positions used by the formula.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">progress_states; token_labels_by_progress_state; initial_progress_states; successors_inside_operation; successors_after_operation_end; completing_progress_states; leaving_progress_states</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The declared plan_progress enum values; graph.py positions; starts; inside; ends; complete; repeating_starts plus finished</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The progress positions, their token labels and initial positions, the successors inside an operation and after an operation end, the positions that complete a subtask, and the positions that leave one.</td></tr>
    <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">operation_limit; skill_language; plan_vocabulary</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">graph.py max_operations; language; vocabulary</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Generation configuration and token vocabulary.</td></tr>
  <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>plan; first_operation; pattern_start_allowed; pattern_complete</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>world.plan; world.pattern_first_operation; world.pattern_start_allowed; world.pattern_complete</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Plan identity, the first-operation flag, and start/completion observations from compiled progress.</td></tr>
</tbody>
</table>

The examples show how the compiler uses skill schemas and position facts. The grammar examples spell out disjunctions with `orL`; a disjunction containing one alternative has that alternative's meaning. Names such as `required_skills_supported` and `entity_value_usable` remain observed concepts, with their grounding described in the source map.

## Grammar rule families: eight logical constraints

All rows in this section belong to the grammar and remain enforced at every DFA-enabled level. Each has the explicit name shown below; prompt rules 1 and 2 of `--prompt-constraints` word the first four (`official/prompt_constraints.py`).

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 23%;">
    <col style="width: 9%;">
    <col style="width: 40%;">
    <col style="width: 28%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="23%" style="width: 23%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Family</th>
      <th scope="col" width="9%" style="width: 9%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th>
      <th scope="col" width="40%" style="width: 40%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example / effect</th>
      <th scope="col" width="28%" style="width: 28%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>plan_requires_eos</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A sequence without EOS cannot accept. At least one end token is required.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L171">test_regr/VLABenchAgentInterface/graph.py:171</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>atLeastAL(
    eos(&#x27;p&#x27;),
    1,
    name=&#x27;plan_requires_eos&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>plan_eos_closure</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">After EOS, the only legal labels are further EOS labels. Repeated EOS is permitted; <code style="white-space: normal; overflow-wrap: anywhere;">EOS, skill:pick</code> is rejected.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L172">test_regr/VLABenchAgentInterface/graph.py:172</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    adjacent_tokens(&#x27;t&#x27;),
    ifL(
        eos(&#x27;first_position&#x27;, path=(&#x27;t&#x27;, first_token_relation)),
        eos(&#x27;next_position&#x27;, path=(&#x27;t&#x27;, second_token_relation)),
    ),
    name=&#x27;plan_eos_closure&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>plan_token_budget</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At most <code style="white-space: normal; overflow-wrap: anywhere;">12 * 5 = 60</code> non-EOS tokens in the baseline. EOS padding does not consume this budget.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L173">test_regr/VLABenchAgentInterface/graph.py:173</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>atMostAL(
    notL(eos(&#x27;p&#x27;)),
    operation_limit * 5,
    name=&#x27;plan_token_budget&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>plan_operation_budget</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At most 12 skill tokens; a custom language may tighten the limit through <code style="white-space: normal; overflow-wrap: anywhere;">language.maximum</code>.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L174">test_regr/VLABenchAgentInterface/graph.py:174</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>atMostAL(
    orL(
        *(
            generation_context.token_value(f&#x27;skill:{skill_name}&#x27;, &#x27;p&#x27;)
            for skill_name in plan_vocabulary.skills
        ),
    ),
    min(operation_limit, skill_language.maximum),
    name=&#x27;plan_operation_budget&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">plan_progress_positions</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Every token has exactly one progress position: the skill position of a subtask step, the argument-name or entity position of one of its roles, or <code style="white-space: normal; overflow-wrap: anywhere;">finished</code>. Each position allows only its token (an entity position allows <code style="white-space: normal; overflow-wrap: anywhere;">obj:0</code> .. <code style="white-space: normal; overflow-wrap: anywhere;">obj:63</code>), and the plan starts at the first skill of a declared root pattern. <code style="white-space: normal; overflow-wrap: anywhere;">place(obj:0)</code> cannot start a plan.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L106">test_regr/VLABenchAgentInterface/graph.py:106</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>andL(
    exactL(*(progress_states[name](&#x27;p&#x27;) for name in token_labels_by_progress_state), 1),
    *(
        ifL(
            progress_states[name](&#x27;p&#x27;),
            orL(*(generation_context.token_value(token_label, &#x27;p&#x27;) for token_label in token_labels)),
        )
        for name, token_labels in token_labels_by_progress_state.items()
    ),
    ifL(
        sequence_start(&#x27;s&#x27;),
        orL(*(
            progress_states[name](&#x27;first_position&#x27;, path=(&#x27;s&#x27;, start_token_relation))
            for name in sorted(initial_progress_states)
        )),
    ),
    name=&#x27;plan_progress_positions&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">plan_operation_arguments</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Inside an operation, the skill is followed by the argument name of its first role, an argument name by its entity, and an entity by the next required role. <code style="white-space: normal; overflow-wrap: anywhere;">skill:pick, skill:place</code> fails: the pick has no <code style="white-space: normal; overflow-wrap: anywhere;">arg:target_entity_name, obj:i</code>. A skill whose required roles no id can fill is a dead end.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L119">test_regr/VLABenchAgentInterface/graph.py:119</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    adjacent_tokens(&#x27;t&#x27;),
    andL(*(
        ifL(
            progress_states[current](&#x27;current_position&#x27;, path=(&#x27;t&#x27;, first_token_relation)),
            orL(*(
                progress_states[following](&#x27;next_position&#x27;, path=(&#x27;t&#x27;, second_token_relation))
                for following in sorted(successors)
            )) if successors else notL(
                progress_states[current](&#x27;current_position&#x27;, path=(&#x27;t&#x27;, first_token_relation))
            ),
        )
        for current, successors in successors_inside_operation.items()
    )),
    name=&#x27;plan_operation_arguments&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">plan_pattern_steps</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">An operation end (its last required entity, or any completed optional pair) is followed by its next optional role, the next step of its pattern, a repeating subtask start or <code style="white-space: normal; overflow-wrap: anywhere;">finished</code>. A completed <code style="white-space: normal; overflow-wrap: anywhere;">pick, place</code> cannot continue with another <code style="white-space: normal; overflow-wrap: anywhere;">place</code>, which starts no subtask.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L121">test_regr/VLABenchAgentInterface/graph.py:121</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    adjacent_tokens(&#x27;t&#x27;),
    andL(*(
        ifL(
            progress_states[current](&#x27;current_position&#x27;, path=(&#x27;t&#x27;, first_token_relation)),
            orL(*(
                progress_states[following](&#x27;next_position&#x27;, path=(&#x27;t&#x27;, second_token_relation))
                for following in sorted(successors | leaving_progress_states)
            )),
        )
        for current, successors in successors_after_operation_end.items()
    )),
    name=&#x27;plan_pattern_steps&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">plan_only_completed_subtasks_end</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A subtask start or <code style="white-space: normal; overflow-wrap: anywhere;">finished</code> may follow only a position that completes its subtask (or <code style="white-space: normal; overflow-wrap: anywhere;">finished</code>), and an ended plan stays ended. A lone <code style="white-space: normal; overflow-wrap: anywhere;">pick</code> of <code style="white-space: normal; overflow-wrap: anywhere;">pick, place</code> cannot end the plan, and <code style="white-space: normal; overflow-wrap: anywhere;">pick, press</code> is rejected.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../graph.py#L123">test_regr/VLABenchAgentInterface/graph.py:123</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    adjacent_tokens(&#x27;t&#x27;),
    andL(
        ifL(
            orL(*(
                progress_states[name](&#x27;next_position&#x27;, path=(&#x27;t&#x27;, second_token_relation))
                for name in sorted(leaving_progress_states)
            )),
            orL(*(
                progress_states[name](&#x27;current_position&#x27;, path=(&#x27;t&#x27;, first_token_relation))
                for name in sorted({*completing_progress_states, &#x27;finished&#x27;})
            )),
        ),
        ifL(
            progress_states[&#x27;finished&#x27;](&#x27;current_position&#x27;, path=(&#x27;t&#x27;, first_token_relation)),
            progress_states[&#x27;finished&#x27;](&#x27;next_position&#x27;, path=(&#x27;t&#x27;, second_token_relation)),
        ),
    ),
    name=&#x27;plan_only_completed_subtasks_end&#x27;,
)</code></pre></td>
    </tr>
  </tbody>
</table>

The four position formulas read one shared auxiliary concept, `plan_progress`, an `EnumConcept` whose values are generated from the skill-argument table and the pattern list: one skill position per subtask step, two positions (argument name, entity) per role, and `finished`. The position is hidden memory: an entity token alone does not say which role of which step it fills. The generation compiler projects every active formula that reads `plan_progress` jointly (`domiknows/generation/dfa/auxiliary.py`), so the positions are eliminated once, never per formula.

Each formula can be deactivated alone. Switching off `plan_operation_arguments`, `plan_pattern_steps` or `plan_only_completed_subtasks_end` loosens only its own restriction (`test_each_grammar_rule_is_its_own_switch` in `test/test_declarative_generation.py`); switching off `plan_progress_positions` removes all four. Together they accept exactly the language of the former single `plan_skill_patterns_and_arguments` formula (paired byte-transition check in `test/test_native_grammar_lcs.py`).

Further behaviour of the position formulas:

- **Optional argument suffix:** `push` may omit its destination or append `arg:target_container_name, obj:i`; each completed optional pair is an operation end.
- **Shared prefixes:** `pick, pour` and `pick, pour, place` share a prefix; both interpretations remain possible until the tokens decide.
- **Repetition and empty plans:** another subtask may follow a completed one when the language repeats; task-specific continuations may forbid repetition or allow an empty plan (`finished` as a start).

The 13 declared subtask skill patterns are defined at [test_regr/VLABenchAgentInterface/world_domain.py:20](../world_domain.py#L20):

- `pick, lift, pull`
- `pick, lift, place`
- `pick, pour, place`
- `pick, push, place`
- `pick, push, pull`
- `pick, place`
- `pick, insert`
- `pick, pour`
- `pick, pull`
- `pick, lift`
- `pick, push`
- `pick, open_door`
- `press`

Skill role data are defined at [test_regr/VLABenchAgentInterface/world_domain.py:123](../world_domain.py#L123). A pointer within the 64-label vocabulary is syntactically legal; whether it resolves to a supplied scene entity is checked by world knowledge. Labels outside the generation vocabulary cannot match the declared token alternatives. The baseline does not allow an empty plan. Task-specific continuation declarations can alter roots, patterns, repetition, bounds, and empty-plan permission, so the resulting formulas can differ from this baseline.

## Native JSON decoding runs on the same grammar

The native JSON decoder of the official protocol (and of every native profile) uses the eight grammar formulas above; there is no second grammar declaration. `create_plan_grammar_graph` in `graph.py` declares them for any skill-argument table and pattern list (`create_planner_generation_graph` calls it with the world graph's), and `plan_language` in `generation_runtime.py` compiles them with the generation compiler for one native profile vocabulary: the profile's skills and argument roles, `obj:0` .. `obj:<entity_count - 1>`, and the profile's subtask patterns and operation budget (benchmark: nine skills, eleven patterns, 16 operations). The compiled DFA is cached per profile, id count and budget (about 7 s for 64 ids and 16 operations).

`NativePlanDFA` is a JSON lexer over that vocabulary's actions. Each finished operation is fed to the compiled DFA as plan tokens (`skill:pick arg:target_entity_name obj:3`); an operation is legal only if the DFA can still end a plan afterwards, and `]` is legal only where the DFA accepts EOS. Argument roles, the id bound, subtask patterns, pattern completion within the budget and the non-empty plan therefore all come from the declared formulas. JSON bytes, whitespace, string escapes and member order remain the lexer's responsibility. The native language is unchanged: the decoder was checked against a frozen copy of the former hand-written DFA (`test/legacy_native_grammar.py`) on every reachable byte transition for the benchmark, world and legacy profiles and a restricted pattern set, and on full-size pattern admission (`test/test_native_grammar_lcs.py`). Deactivating a formula changes the language once the grammar is compiled again; the generation compiler skips inactive formulas.

## Causal (id-only) DFA rules: 3 logical constraints

These rules are the `causal` level of the standard VLABench protocol, the highest level it can ground. `official/causal_graph.py` declares three formulas and compiles them with the generic DomiKnowS predicate compiler. `CausalPlanDFA.admits` evaluates that compiled program at both partial-id reachability checks and operation closure. Rule names are labels: changing a formula, removing it, or making it inactive changes the language after creating a new DFA. An already compiled DFA retains its snapshot.

Each formula binds `operation` to the candidate operation. `pick`, `place`, `insert`, `pour`, and `push` are skill concepts under the graph's operation concept; the grammar already determines the skill. `target_is_subject` observes equality with the object picked in the current subtask; `target_used_in_subtask` observes membership in its earlier destinations; `target_was_destination` observes membership in all earlier destinations. These are comparisons of plan ids, computed before the candidate executes, without scene metadata or task identity. They are not precomputed legality flags.

The prefix state stores `(subject, local_destinations, former_destinations)`. Pick/press start a subtask, reset local destinations, and set the subject to the picked id or to none for press. A destination operation appends its id to local and plan-wide history. This state update accumulates observations; it does not refuse actions. Native JSON syntax, EOS, byte-token projection, and this observation lifecycle remain runtime responsibilities; the operation budget, argument roles, id bound and subtask patterns are the [grammar formulas](#native-json-decoding-runs-on-the-same-grammar). No additional state-update logical constraints are counted.

Ids are pruned as soon as no grammatical operation satisfies the compiled formulas; whitespace before a refused closing brace is also refused. Existing checks found no violations in the 4,500 reference plans; this declaration refactor was validated locally without rerunning that dataset evaluation.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
<colgroup><col style="width: 25%;"><col style="width: 9%;"><col style="width: 39%;"><col style="width: 27%;"></colgroup>
<thead><tr><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule family</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example and meaning</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th></tr></thead>
<tbody>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>anti_self_placement</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Reject a destination equal to the current picked subject. The guard covers place, insert, pour and push. Example: <code>pick 2, place 2</code>.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/causal_graph.py#L52">official/causal_graph.py:52</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    orL(place(&quot;operation&quot;), insert(&quot;operation&quot;), pour(&quot;operation&quot;), push(&quot;operation&quot;)),
    notL(target_is_subject(&quot;operation&quot;)),
    name=&quot;anti_self_placement&quot;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>distinct_subtask_destinations</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Reject reuse of destination 3 within one subtask. A later subtask may use 3 again. Example: <code>pick 2, pour 3, place 3</code>.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/causal_graph.py#L58">official/causal_graph.py:58</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    orL(place(&quot;operation&quot;), insert(&quot;operation&quot;), pour(&quot;operation&quot;), push(&quot;operation&quot;)),
    notL(target_used_in_subtask(&quot;operation&quot;)),
    name=&quot;distinct_subtask_destinations&quot;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>destinations_stay_put</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Reject picking 3 after it served as a destination in an earlier operation. Example: <code>pick 2, place 3, pick 3, place 4</code>.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/causal_graph.py#L64">official/causal_graph.py:64</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    pick(&quot;operation&quot;),
    notL(target_was_destination(&quot;operation&quot;)),
    name=&quot;destinations_stay_put&quot;,
)</code></pre></td></tr>
</tbody>
</table>

The official protocol still does not enforce scene-based pointer classification or the generic repeated-pick rule. Repeated picks of a non-destination stay permitted, including chemistry-experiment patterns. Pointer bounds remain the grammar vocabulary's ids below the configured `entity_count` (64 in the official setup) unless `--scene-ids` is set; then the `scene_ids_bound_targets` formula below bounds them. The three declarations are independent of the generic/scene/task world groups; their counts are not cumulative with those groups.

The world graph declares the same three rules as its `causal` group (`_declare_causal_rules`, [world_graph.py:181](../world_graph.py#L181)), so `--knowledge causal` also constrains the Joint and internal graph decoders. They read the world facts `subject_equals_destination`, `destination_used_in_subtask` and `target_was_destination`, which `semantics.py` grounds from the prefix (`PlanSemanticState.subtask_destinations` and `former_destinations`); the graph DFA and DataNode verification agree on them in the bounded-equivalence test.

```text
ifL(operation('op'), notL(andL(has_target_container('op'), orL(place('op'), insert('op'), pour('op'), push('op')),
                               subject_equals_destination('op'))), name='causal__anti_self_placement')
ifL(operation('op'), notL(andL(has_target_container('op'), orL(place('op'), insert('op'), pour('op'), push('op')),
                               destination_used_in_subtask('op'))), name='causal__distinct_subtask_destinations')
ifL(operation('op'), notL(andL(pick('op'), has_target_entity('op'), target_was_destination('op'))),
    name='causal__destinations_stay_put')
```

## Episode decoding knowledge: 5 logical constraints

The model's answers to the official protocol's stage-one questions, and the internal frozen-VLM path's instruction object candidates, are observations of one episode. `official/decoding_graph.py` declares the formulas that decide what they allow, and `KnowledgePlanDFA` (`official/knowledge_dfa.py`) compiles them with the same predicate compiler as the causal graph, together with the causal formulas when `--constraints causal` is set. The answers never configure the grammar directly: the DFA keeps the full grammar (64 ids, all benchmark patterns, the operation budget) and the compiled program refuses operations and plan endings. Each restriction was checked against the former procedural DFA on every bounded plan and on every prefix of a compact and a pretty-printed plan; removing or deactivating a formula changes acceptance after the DFA is rebuilt.

Operation observations: `press`, `first_operation`, `press_answer_yes` (the model answered Yes to the press question), `has_target`, `scene_bound_read` and `target_within_scene_bound` (the id is at most the largest tag number the model read), `patterns_chosen` and `continues_chosen_pattern` (the operation extends a named pattern that still fits the remaining budget), `instruction_candidates_known` and `target_is_instruction_candidate`. Plan observations, at the closing bracket: `plan_patterns_chosen` and `chosen_patterns_complete`. The DFA tracks the named-pattern prefixes as a fourth state field; like the causal fields, it stores facts and refuses nothing.

`--press-question`, `--scene-ids` and `--pattern-first` turn on a question, not a formula. All the formulas are always compiled, but each fires only when its observation exists. Each flag adds one model call per episode before the plan, and its answer supplies that observation. The plan is generated from the same episode input, so the answer limits the DFA without being added to the prompt. `--pattern-first` is skipped after a Yes to the press question. See [Knowledge_QuickStart.md](Knowledge_QuickStart.md#flags-that-ask-the-model-first---protocol-official). [Constraint_Observation_Sources.md](Constraint_Observation_Sources.md) lists the information source of every constraint group, including the ones that rely on the image perception prompt.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
<colgroup><col style="width: 25%;"><col style="width: 9%;"><col style="width: 39%;"><col style="width: 27%;"></colgroup>
<thead><tr><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule family</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example and meaning</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th></tr></thead>
<tbody>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>press_answer_single_press</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A Yes to the press question allows only one operation, a press (<code>--press-question</code>). Example: after Yes, <code>pick 2, place 3</code> and <code>press 0, press 1</code> are refused.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/decoding_graph.py#L59">official/decoding_graph.py:59</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    press_answer_yes(&quot;operation&quot;),
    andL(press(&quot;operation&quot;), first_operation(&quot;operation&quot;)),
    name=&quot;press_answer_single_press&quot;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>scene_ids_bound_targets</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Every object id is at most the largest tag number the model read (<code>--scene-ids</code>). Example: with 6 read, <code>press 7</code> is refused and the prefix <code>3</code> cannot grow into <code>34</code>.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/decoding_graph.py#L63">official/decoding_graph.py:63</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    andL(scene_bound_read(&quot;operation&quot;), has_target(&quot;operation&quot;)),
    target_within_scene_bound(&quot;operation&quot;),
    name=&quot;scene_ids_bound_targets&quot;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>chosen_patterns_continue</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Each operation extends a subtask pattern the model named and that still fits the operation budget (<code>--pattern-first</code>). Example: with only <code>press</code> named, the prefix <code>pi</code> of <code>pick</code> is refused at once.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/decoding_graph.py#L67">official/decoding_graph.py:67</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    patterns_chosen(&quot;operation&quot;),
    continues_chosen_pattern(&quot;operation&quot;),
    name=&quot;chosen_patterns_continue&quot;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>chosen_patterns_complete</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The plan ends on a complete named pattern. Example: with <code>pick, pour, place</code> named, <code>pick 0, pour 1</code> cannot close. This formula alone fixes the accepted plans; the continuation formula prunes earlier.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/decoding_graph.py#L69">official/decoding_graph.py:69</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    plan_patterns_chosen(&quot;plan&quot;),
    chosen_patterns_complete(&quot;plan&quot;),
    name=&quot;chosen_patterns_complete&quot;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>instruction_candidates_bound_targets</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">When the instruction grounds candidates for a skill and role (<code>object_grounding.instruction_object_constraints</code>, internal frozen-VLM <code>dfa</code>/<code>hmm</code> modes; or <code>perceived_object_constraints</code> from image-predicted object kinds under <code>--protocol official</code>), the id must be one of them. Example: for <code>Put the apple into the plate_seen</code>, <code>pick</code> must name the apple.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/decoding_graph.py#L72">official/decoding_graph.py:72</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    instruction_candidates_known(&quot;operation&quot;),
    target_is_instruction_candidate(&quot;operation&quot;),
    name=&quot;instruction_candidates_bound_targets&quot;,
)</code></pre></td></tr>
</tbody>
</table>

The HMM action lookahead (`--hmm`) steers this DFA as well. It ranks only the tokens the compiled formulas leave legal, but its action inventory and pattern automaton are those of the full grammar, so its scores can differ slightly from runs made when the answers restricted the grammar itself.

## Official selection knowledge: 9 logical constraints

Ordinal and named-card instructions under `--protocol official` with image perception ("Please pick the 2nd poker from left to right", "fetch the second book from the left on the bottom layer", "Please pick the the 2nd largest poker", "Please pick the poker jack of spades"). `official/selection_graph.py` declares the formulas in a standalone graph and compiles them with `compile_predicate_constraints` over three variables: the request `q`, the tag being chosen `s` and the counted tags `o`. `official/selection_observations.py` supplies the observations: `rank_1` .. `rank_8` and `property_requested` from the instruction; `member` (the predicted kind names the group noun, or the tag shows a card face), `selection_precedes` (strictly ordered image boxes, viewer's left and bottom, or card values with ace high) and `shows_property` from perception. `SelectionGraph.admitted` grounds the program once per visible tag, and the admitted tags become `pick` candidates of `instruction_candidates_bound_targets`. Any unsure observation (an object below the confidence threshold, overlapping boxes, an unread or tied value, more than eight members) supplies no request, so nothing is restricted. Deactivating a formula and calling `recompiled()` removes it.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
<colgroup><col style="width: 25%;"><col style="width: 9%;"><col style="width: 39%;"><col style="width: 27%;"></colgroup>
<thead><tr><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule family</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example and meaning</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th></tr></thead>
<tbody>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>ordinal_rank_1</code> .. <code>ordinal_rank_8</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">8</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The chosen tag is a group member with exactly k &minus; 1 members before it, a counting (<code>exactL</code>) constraint per k. Example: pokers at x = 0.1, 0.35 and 0.6, "2nd poker from left to right": only the middle tag is admitted.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/selection_graph.py#L74">official/selection_graph.py:74</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    andL(rank_k(&quot;q&quot;), chosen(&quot;q&quot;, &quot;s&quot;)),
    andL(member(&quot;q&quot;, &quot;s&quot;), exactL(andL(member(&quot;q&quot;, &quot;o&quot;), selection_precedes(&quot;q&quot;, &quot;o&quot;, &quot;s&quot;)), limit=k - 1)),
    name=&quot;ordinal_rank_k&quot;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>chosen_has_requested_property</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A named card request admits only tags whose read face matches. Example: "Please pick the poker jack of clubs" admits the tag read as (11, clubs).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/selection_graph.py#L77">official/selection_graph.py:77</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(
    andL(property_requested(&quot;q&quot;), chosen(&quot;q&quot;, &quot;s&quot;)),
    shows_property(&quot;q&quot;, &quot;s&quot;),
    name=&quot;chosen_has_requested_property&quot;,
)</code></pre></td></tr>
</tbody>
</table>

## Complex task knowledge: 26 logical constraints

The four bindable complex tasks are declared in `knowledge/complex_lcs.py`, generated from `knowledge/tables.py` (`RECIPES`, `COMPLEX_ROLE_FRAGMENTS`, `COMPLEX_TASK_ROLES`, `HAMMER_CHAIN`). The rules are active with the task group (`task`) and are relayed by `ComplexMonitor` (through `domiknows/generation/lc_relay.py`) into the `affordance`, `destination`, `milestone_order` and `goal_completion` families, so the graph DFA and the DataNode verifier enforce them through the existing `grounded__*` constraints. The context `q` identifies the request at an operation or at completion. The relations `subject_of(q, x)` and `destination_of(q, y)` bind arguments of the same operation. History, roles and final observations carry that same context.

Observations, produced by `complex_grounding.py` and `complex_event` without any rule: the task, the recipe(s) named in the instruction, which scene entities uniquely bind each role (plate, shelf, flask, table, hammer, nail, counter, the painting the instruction names, the books with their century keys, the reagents the instruction names as solutions), which foods are present, the books' years and whether the instruction asks for the reverse order, the operation, the operations performed so far (`GroundedState.performed`, recorded only for monitors that read history) and, at the end, the final `at`, `pushed_to` and `poured_into` facts with whether each is known. Cooking requires a unique plate and a complete set of ingredients in the scene. The skill sequences, the chemistry skill cycle and reusable formulae, and the book task's `pull` release stay planning facts generated from `COMPLEX_SKILL_TEMPLATES` and `COMPLEX_EFFECTS`: the first two are enforced by the task-sequence constraints, reuse by `no_redundant_repeated_picks`, and the release is transition dynamics checked by the holding constraints. `texas_holdem` has no rule (its winning hand cannot be inferred from inputs).

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
<colgroup><col style="width: 30%;"><col style="width: 9%;"><col style="width: 14%;"><col style="width: 47%;"></colgroup>
<thead><tr><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule family</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Requirement family</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Meaning</th></tr></thead>
<tbody>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__&lt;task&gt;__pick</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">4</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">affordance</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A pick takes only an object the task binds: an ingredient of the named recipe, a book, a named reagent, the hammer or the painting.</td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__&lt;task&gt;__…destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">7</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A recipe ingredient goes to the plate, a book to the shelf, a reagent is poured into the flask and placed on the table, the hammer pushes the nail and returns to the counter, the painting goes to the nail.</td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__book__order, …__shelve_after_pick, complex__chemistry__return_after_pour, complex__hammer__predecessor</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">4</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">milestone_order</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Read from the operations already performed: a book is picked only after every earlier book (in the requested direction) is shelved and pushed only after it is picked; a reagent returns to the table only after it was poured; each hammer step follows the previous one. A decoder is stopped at the first operation that breaks the order.</td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__&lt;task&gt;__placed|shelved|poured|placed|steps_done</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">5</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end of the plan every required step is done (hard).</td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__&lt;task&gt;__at|pushed_to|poured_into</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">6</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end of the plan each goal fact holds when it is known (open-world: an unknown fact is not enforced).</td></tr>
</tbody>
</table>

### Cooking requests

Both planners use the same four cooking formulas. The command supplies explicit ingredients.
For a named dish, the recipe table supplies any implicit ingredients. For example,
the steak and potato skillet also requires onion. Repeated mentions count once.
The loader matches multiword ingredients first, so sweet potato alone never requires a second potato.
A request can also list ingredients directly without naming a dish.

The full inventory now contains **134 declarations** across profiles. The narrower tables
in this document count 92. The remaining 42 comprise two official world rules,
one official episode rule, nine selection rules, four articulation rules, eleven poker
rules and fifteen research rules.

### Every complex-task rule

The painting chain relates step `i` to predecessor `j` in context `q`. Variables `e`, `c`, `v` and `w` range over scene entities. Each `existsL` binds its own local witness.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
<colgroup><col style="width: 27%;"><col style="width: 12%;"><col style="width: 38%;"><col style="width: 23%;"></colgroup>
<thead><tr><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Requirement family</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Meaning</th><th scope="col" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th></tr></thead>
<tbody>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__cook__pick</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">affordance</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A pick must select a required ingredient.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L79">knowledge/complex_lcs.py:79</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__cook_dishes(&#x27;q&#x27;),
         role_bound__plate(&#x27;q&#x27;),
         role_bound__ingredient(&#x27;q&#x27;),
         op__pick(&#x27;q&#x27;), subject_of(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__ingredient(&#x27;q&#x27;, &#x27;x&#x27;),
    name=&#x27;complex__cook__pick&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__cook__destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">When an operation on an ingredient supplies a destination, that destination must be the requested plate.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L81">knowledge/complex_lcs.py:81</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__cook_dishes(&#x27;q&#x27;),
         role_bound__plate(&#x27;q&#x27;),
         role_bound__ingredient(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__ingredient(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__plate(&#x27;q&#x27;, &#x27;y&#x27;),
    name=&#x27;complex__cook__destination&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__cook__placed</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Before the plan ends, every required ingredient must have been placed on the plate.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L83">knowledge/complex_lcs.py:83</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__cook_dishes(&#x27;q&#x27;),
         role_bound__plate(&#x27;q&#x27;),
         role_bound__ingredient(&#x27;q&#x27;),
         at_completion(&#x27;q&#x27;), role__ingredient(&#x27;q&#x27;, &#x27;e&#x27;)),
    existsL(andL(role__plate(&#x27;q&#x27;, &#x27;c&#x27;), done__place(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;))),
    name=&#x27;complex__cook__placed&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__cook__at</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">When its final location is known, each required ingredient must still be on the plate.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L86">knowledge/complex_lcs.py:86</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__cook_dishes(&#x27;q&#x27;),
         role_bound__plate(&#x27;q&#x27;),
         role_bound__ingredient(&#x27;q&#x27;),
         at_completion(&#x27;q&#x27;), role__ingredient(&#x27;q&#x27;, &#x27;e&#x27;), role__plate(&#x27;q&#x27;, &#x27;c&#x27;)),
    orL(notL(known__at(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)), final__at(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)),
    name=&#x27;complex__cook__at&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__book__pick</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">affordance</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A pick takes a book.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L94">knowledge/complex_lcs.py:94</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__book_rearrange(&#x27;q&#x27;),
         role_bound__shelf(&#x27;q&#x27;),
         books_keyed(&#x27;q&#x27;),
         op__pick(&#x27;q&#x27;), subject_of(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__book(&#x27;q&#x27;, &#x27;x&#x27;),
    name=&#x27;complex__book__pick&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__book__destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A book goes to the shelf.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L95">knowledge/complex_lcs.py:95</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__book_rearrange(&#x27;q&#x27;),
         role_bound__shelf(&#x27;q&#x27;),
         books_keyed(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__book(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__shelf(&#x27;q&#x27;, &#x27;y&#x27;),
    name=&#x27;complex__book__destination&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__book__order</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">milestone_order</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A book is picked only after every book before it, in the requested direction, was pushed to the shelf.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L97">knowledge/complex_lcs.py:97</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__book_rearrange(&#x27;q&#x27;),
         role_bound__shelf(&#x27;q&#x27;),
         books_keyed(&#x27;q&#x27;),
         op__pick(&#x27;q&#x27;), subject_of(&#x27;q&#x27;, &#x27;x&#x27;),
         role__book(&#x27;q&#x27;, &#x27;x&#x27;),
         notL(done__pick(&#x27;q&#x27;, &#x27;x&#x27;)),
         role__book(&#x27;q&#x27;, &#x27;c&#x27;),
         orL(andL(notL(asks_reverse(&#x27;q&#x27;)), earlier_year(&#x27;q&#x27;, &#x27;c&#x27;, &#x27;x&#x27;)),
             andL(asks_reverse(&#x27;q&#x27;), earlier_year(&#x27;q&#x27;, &#x27;x&#x27;, &#x27;c&#x27;)))),
    existsL(andL(role__shelf(&#x27;q&#x27;, &#x27;v&#x27;), done__push(&#x27;q&#x27;, &#x27;c&#x27;, &#x27;v&#x27;))),
    name=&#x27;complex__book__order&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__book__shelve_after_pick</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">milestone_order</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A book is pushed to the shelf only after it was picked.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L101">knowledge/complex_lcs.py:101</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__book_rearrange(&#x27;q&#x27;),
         role_bound__shelf(&#x27;q&#x27;),
         books_keyed(&#x27;q&#x27;),
         op__push(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__book(&#x27;q&#x27;, &#x27;x&#x27;),
         role__shelf(&#x27;q&#x27;, &#x27;y&#x27;),
         notL(done__push(&#x27;q&#x27;, &#x27;x&#x27;, &#x27;y&#x27;))),
    done__pick(&#x27;q&#x27;, &#x27;x&#x27;),
    name=&#x27;complex__book__shelve_after_pick&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__book__shelved</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end every book was picked and pushed to the shelf (hard).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L104">knowledge/complex_lcs.py:104</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__book_rearrange(&#x27;q&#x27;),
         role_bound__shelf(&#x27;q&#x27;),
         books_keyed(&#x27;q&#x27;),
         at_completion(&#x27;q&#x27;),
         role__book(&#x27;q&#x27;, &#x27;e&#x27;)),
    andL(done__pick(&#x27;q&#x27;, &#x27;e&#x27;),
         existsL(andL(role__shelf(&#x27;q&#x27;, &#x27;c&#x27;), done__push(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)))),
    name=&#x27;complex__book__shelved&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__book__pushed_to</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end every book is pushed to the shelf when that fact is known (open-world).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L107">knowledge/complex_lcs.py:107</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__book_rearrange(&#x27;q&#x27;),
         role_bound__shelf(&#x27;q&#x27;),
         books_keyed(&#x27;q&#x27;),
         at_completion(&#x27;q&#x27;),
         role__book(&#x27;q&#x27;, &#x27;e&#x27;),
         role__shelf(&#x27;q&#x27;, &#x27;c&#x27;)),
    orL(notL(known__pushed_to(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)), final__pushed_to(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)),
    name=&#x27;complex__book__pushed_to&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__pick</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">affordance</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A pick takes a reagent the instruction names as a solution.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L112">knowledge/complex_lcs.py:112</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         op__pick(&#x27;q&#x27;), subject_of(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__reagent(&#x27;q&#x27;, &#x27;x&#x27;),
    name=&#x27;complex__chemistry__pick&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__pour_destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A reagent is poured into the flask.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L115">knowledge/complex_lcs.py:115</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         op__pour(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__reagent(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__flask(&#x27;q&#x27;, &#x27;y&#x27;),
    name=&#x27;complex__chemistry__pour_destination&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__poured</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end every reagent was poured into the flask (hard).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L118">knowledge/complex_lcs.py:118</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         at_completion(&#x27;q&#x27;),
         role__reagent(&#x27;q&#x27;, &#x27;e&#x27;)),
    existsL(andL(role__flask(&#x27;q&#x27;, &#x27;c&#x27;), done__pour(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;))),
    name=&#x27;complex__chemistry__poured&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__place_destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A reagent is placed on the table.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L115">knowledge/complex_lcs.py:115</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         op__place(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__reagent(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__table(&#x27;q&#x27;, &#x27;y&#x27;),
    name=&#x27;complex__chemistry__place_destination&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__placed</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end every reagent was placed on the table (hard).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L118">knowledge/complex_lcs.py:118</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         at_completion(&#x27;q&#x27;),
         role__reagent(&#x27;q&#x27;, &#x27;e&#x27;)),
    existsL(andL(role__table(&#x27;q&#x27;, &#x27;c&#x27;), done__place(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;))),
    name=&#x27;complex__chemistry__placed&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__return_after_pour</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">milestone_order</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A reagent returns to the table only after it was poured into the flask.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L121">knowledge/complex_lcs.py:121</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         op__place(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__reagent(&#x27;q&#x27;, &#x27;x&#x27;),
         role__table(&#x27;q&#x27;, &#x27;y&#x27;),
         notL(done__place(&#x27;q&#x27;, &#x27;x&#x27;, &#x27;y&#x27;))),
    existsL(andL(role__flask(&#x27;q&#x27;, &#x27;v&#x27;), done__pour(&#x27;q&#x27;, &#x27;x&#x27;, &#x27;v&#x27;))),
    name=&#x27;complex__chemistry__return_after_pour&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__poured_into</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end every reagent is in the flask when that fact is known (open-world).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L124">knowledge/complex_lcs.py:124</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         at_completion(&#x27;q&#x27;),
         role__reagent(&#x27;q&#x27;, &#x27;e&#x27;),
         role__flask(&#x27;q&#x27;, &#x27;c&#x27;)),
    orL(notL(known__poured_into(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)), final__poured_into(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)),
    name=&#x27;complex__chemistry__poured_into&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__chemistry__at</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end every reagent is on the table when that fact is known (open-world).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L125">knowledge/complex_lcs.py:125</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__take_chemistry_experiment(&#x27;q&#x27;),
         role_bound__flask(&#x27;q&#x27;),
         role_bound__table(&#x27;q&#x27;),
         existsL(role__reagent(&#x27;q&#x27;, &#x27;v&#x27;)),
         at_completion(&#x27;q&#x27;),
         role__reagent(&#x27;q&#x27;, &#x27;e&#x27;),
         role__table(&#x27;q&#x27;, &#x27;c&#x27;)),
    orL(notL(known__at(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)), final__at(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)),
    name=&#x27;complex__chemistry__at&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__hammer__pick</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">affordance</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A pick takes the hammer or the painting.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L136">knowledge/complex_lcs.py:136</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;),
         role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;),
         role_bound__painting(&#x27;q&#x27;),
         op__pick(&#x27;q&#x27;), subject_of(&#x27;q&#x27;, &#x27;x&#x27;)),
    orL(role__hammer(&#x27;q&#x27;, &#x27;x&#x27;), role__painting(&#x27;q&#x27;, &#x27;x&#x27;)),
    name=&#x27;complex__hammer__pick&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__hammer__push_hammer_destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The hammer pushes the nail.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L139">knowledge/complex_lcs.py:139</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;),
         role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;),
         role_bound__painting(&#x27;q&#x27;),
         op__push(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__hammer(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__nail(&#x27;q&#x27;, &#x27;y&#x27;),
    name=&#x27;complex__hammer__push_hammer_destination&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__hammer__place_hammer_destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The hammer is placed on the counter.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L139">knowledge/complex_lcs.py:139</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;),
         role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;),
         role_bound__painting(&#x27;q&#x27;),
         op__place(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__hammer(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__counter(&#x27;q&#x27;, &#x27;y&#x27;),
    name=&#x27;complex__hammer__place_hammer_destination&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__hammer__push_painting_destination</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">destination</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The painting is pushed to the nail.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L139">knowledge/complex_lcs.py:139</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;),
         role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;),
         role_bound__painting(&#x27;q&#x27;),
         op__push(&#x27;q&#x27;),
         subject_of(&#x27;q&#x27;, &#x27;x&#x27;), destination_of(&#x27;q&#x27;, &#x27;y&#x27;),
         role__painting(&#x27;q&#x27;, &#x27;x&#x27;)),
    role__nail(&#x27;q&#x27;, &#x27;y&#x27;),
    name=&#x27;complex__hammer__push_painting_destination&#x27;
)</code></pre></td></tr>
<tr><td><code>complex__hammer__predecessor</code></td><td>milestone_order</td><td>Before performing a new step in the painting chain, complete its predecessor.</td><td><a href="../knowledge/complex_lcs.py#L147">knowledge/complex_lcs.py:147</a></td></tr>
<tr data-constraint-example="true"><td colspan="4"><strong>DomiKnowS formula</strong><pre><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;), role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;), role_bound__painting(&#x27;q&#x27;),
         matches_operation(&#x27;q&#x27;, &#x27;i&#x27;), notL(same_operation_done(&#x27;q&#x27;, &#x27;i&#x27;)),
         requires_predecessor(&#x27;q&#x27;, &#x27;i&#x27;, &#x27;j&#x27;)),
    step_completed(&#x27;q&#x27;, &#x27;j&#x27;),
    name=&#x27;complex__hammer__predecessor&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__hammer__steps_done</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end all five steps of the chain are done (hard).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L150">knowledge/complex_lcs.py:150</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;),
         role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;),
         role_bound__painting(&#x27;q&#x27;),
         at_completion(&#x27;q&#x27;)),
    andL(existsL(andL(role__hammer(&#x27;q&#x27;, &#x27;v&#x27;), done__pick(&#x27;q&#x27;, &#x27;v&#x27;))),
         existsL(andL(role__hammer(&#x27;q&#x27;, &#x27;v&#x27;),
                      existsL(andL(role__nail(&#x27;q&#x27;, &#x27;w&#x27;), done__push(&#x27;q&#x27;, &#x27;v&#x27;, &#x27;w&#x27;))))),
         existsL(andL(role__hammer(&#x27;q&#x27;, &#x27;v&#x27;),
                      existsL(andL(role__counter(&#x27;q&#x27;, &#x27;w&#x27;), done__place(&#x27;q&#x27;, &#x27;v&#x27;, &#x27;w&#x27;))))),
         existsL(andL(role__painting(&#x27;q&#x27;, &#x27;v&#x27;), done__pick(&#x27;q&#x27;, &#x27;v&#x27;))),
         existsL(andL(role__painting(&#x27;q&#x27;, &#x27;v&#x27;),
                      existsL(andL(role__nail(&#x27;q&#x27;, &#x27;w&#x27;), done__push(&#x27;q&#x27;, &#x27;v&#x27;, &#x27;w&#x27;)))))),
    name=&#x27;complex__hammer__steps_done&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__hammer__at_counter</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end the hammer is on the counter when that fact is known (open-world).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L153">knowledge/complex_lcs.py:153</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;),
         role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;),
         role_bound__painting(&#x27;q&#x27;),
         at_completion(&#x27;q&#x27;),
         role__hammer(&#x27;q&#x27;, &#x27;e&#x27;),
         role__counter(&#x27;q&#x27;, &#x27;c&#x27;)),
    orL(notL(known__at(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)), final__at(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)),
    name=&#x27;complex__hammer__at_counter&#x27;
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>complex__hammer__pushed_to_nail</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">goal_completion</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">At the end the painting is pushed to the nail when that fact is known (open-world).</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/complex_lcs.py#L154">knowledge/complex_lcs.py:154</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere;"><code>ifL(andL(task__hammer_nail_and_hang_picture(&#x27;q&#x27;),
         role_bound__hammer(&#x27;q&#x27;),
         role_bound__nail(&#x27;q&#x27;),
         role_bound__counter(&#x27;q&#x27;),
         role_bound__painting(&#x27;q&#x27;),
         at_completion(&#x27;q&#x27;),
         role__painting(&#x27;q&#x27;, &#x27;e&#x27;),
         role__nail(&#x27;q&#x27;, &#x27;c&#x27;)),
    orL(notL(known__pushed_to(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)), final__pushed_to(&#x27;q&#x27;, &#x27;e&#x27;, &#x27;c&#x27;)),
    name=&#x27;complex__hammer__pushed_to_nail&#x27;
)</code></pre></td></tr>
</tbody>
</table>

Compared with the former templates on every plan prefix the old model admitted (book, reversed book, cook, chemistry, hammer and an unbound episode; up to 6,000 prefixes each), both reject exactly the same operations and the same plan endings. The old pick `selection` diagnostic rows are gone from coverage reports; pick subjects are now an `affordance` rule.

## Physics knowledge: 15 logical constraints

All six QA tasks share the [physics formulas](../knowledge/physics_lcs.py). The instruction supplies the comparison or rank. The [property tables](../knowledge/tables.py) and measured reflectance supply a strict ordering over options. Friction uses reversed slide cost so a faster object ranks higher. Equal values share a rank. The evidence includes every option, independent of which button the planner presses.

| Rule | Count | Requirement |
|---|---:|---|
| `physics__press_option_membership` | 1 | The selected button belongs to the candidate set. |
| `physics__property__max` | 1 | No candidate has a higher value than the selection. |
| `physics__property__min` | 1 | No candidate has a lower value than the selection. |
| `physics__threshold__below` | 1 | A known value must be below the threshold, such as the density of water for floating. |
| `physics__second__n{k}` | 7 | With 2 to 8 options, select the second fastest. |
| `physics__medium__n{k}` | 4 | With 1, 3, 5 or 7 options, select the middle rank. |

The threshold rule joins the chosen option to the question's threshold.

```python
ifL(andL(wants_below('q'), selected('q', 's'), threshold_for('q', 't')),
    orL(notL(known('q', 's')), greater('q', 't', 's')),
    name='physics__threshold__below'
)
```

The maximum rule compares the selection `s` with every candidate `o`. The minimum rule reverses the arguments of `greater`.

```python
ifL(andL(wants_max('q'), selected('q', 's'), candidate('q', 'o')),
    notL(greater('q', 'o', 's')),
    name='physics__property__max'
)
```

For zero-based ascending rank `r` among `n` options, at most `r` candidates may be strictly lower and at most `n - r - 1` strictly higher. Fixed limits require one formula per applicable option count. For example, the median of three allows at most one on either side.

```python
ifL(andL(wants_medium('q'), option_count__3('q'), selected('q', 's')),
    andL(atMostL(andL(candidate('q', 'o'), greater('q', 's', 'o')), limit=1),
         atMostL(andL(candidate('q', 'o'), greater('q', 'o', 's')), limit=1)),
    name='physics__medium__n3'
)
```

An unknown comparison alone cannot disprove a choice. The strict view additionally requires known values to certify a choice. Metadata-assisted reflection requires a decidable answer.

## Generic world families: 9 logical constraints

Every rule here first becomes active at `generic` and stays active at `scene` and `task`. Each rule is one logical constraint using `ifL` as its outermost operator.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 25%;">
    <col style="width: 9%;">
    <col style="width: 39%;">
    <col style="width: 27%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="25%" style="width: 25%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule name / family</th>
      <th scope="col" width="9%" style="width: 9%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th>
      <th scope="col" width="39%" style="width: 39%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example and meaning</th>
      <th scope="col" width="27%" style="width: 27%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">operation_exactly_one_skill</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">An operation labeled both <code style="white-space: normal; overflow-wrap: anywhere;">pick</code> and <code style="white-space: normal; overflow-wrap: anywhere;">press</code> fails; exactly one of the nine skill concepts must hold.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L145">test_regr/VLABenchAgentInterface/world_graph.py:145</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    operation(&#x27;x&#x27;),
    exactL(*(skill_concept(&#x27;x&#x27;) for skill_concept in skill_concepts.values()), 1),
    name=&#x27;operation_exactly_one_skill&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">operation_schema_is_valid</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">pick</code> needs a usable subject and forbids a destination. A present role must have a usable value. This already includes scene membership of supplied references.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L146">test_regr/VLABenchAgentInterface/world_graph.py:146</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    operation(&#x27;x&#x27;),
    orL(
        andL(
            pick(&#x27;x&#x27;),
            has_target_entity(&#x27;x&#x27;),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            notL(has_target_container(&#x27;x&#x27;)),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            place(&#x27;x&#x27;),
            notL(has_target_entity(&#x27;x&#x27;)),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            has_target_container(&#x27;x&#x27;),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            insert(&#x27;x&#x27;),
            notL(has_target_entity(&#x27;x&#x27;)),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            has_target_container(&#x27;x&#x27;),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            pour(&#x27;x&#x27;),
            notL(has_target_entity(&#x27;x&#x27;)),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            has_target_container(&#x27;x&#x27;),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            push(&#x27;x&#x27;),
            notL(has_target_entity(&#x27;x&#x27;)),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            pull(&#x27;x&#x27;),
            notL(has_target_entity(&#x27;x&#x27;)),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            notL(has_target_container(&#x27;x&#x27;)),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            lift(&#x27;x&#x27;),
            notL(has_target_entity(&#x27;x&#x27;)),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            notL(has_target_container(&#x27;x&#x27;)),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            open_door(&#x27;x&#x27;),
            has_target_entity(&#x27;x&#x27;),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            notL(has_target_container(&#x27;x&#x27;)),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
        andL(
            press(&#x27;x&#x27;),
            has_target_entity(&#x27;x&#x27;),
            ifL(has_target_entity(&#x27;x&#x27;), entity_value_usable(&#x27;x&#x27;)),
            notL(has_target_container(&#x27;x&#x27;)),
            ifL(has_target_container(&#x27;x&#x27;), container_value_usable(&#x27;x&#x27;)),
        ),
    ),
    name=&#x27;operation_schema_is_valid&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">transition_matches_subtask_pattern</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Each pair extends the prefix state projected from the declared grammar. In pick, place, pick, press, the first two transitions remain valid and only the last fails. A missing argument does not change these pattern observations.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L150">test_regr/VLABenchAgentInterface/world_graph.py:150</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    transition(&#x27;t&#x27;),
    allowed_transition(&#x27;t&#x27;),
    name=&#x27;transition_matches_subtask_pattern&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">anti_self_placement</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A subject and destination cannot be the same entity when a destination is present and the action is place/pour/insert/push or has a subject role.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L157">test_regr/VLABenchAgentInterface/world_graph.py:157</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    operation(&#x27;x&#x27;),
    notL(
        andL(
            has_target_container(&#x27;x&#x27;),
            subject_equals_destination(&#x27;x&#x27;),
            orL(
                *(
                    skill_concepts[skill_name](&#x27;x&#x27;)
                    for skill_name in (&#x27;place&#x27;, &#x27;pour&#x27;, &#x27;insert&#x27;, &#x27;push&#x27;)
                ),
                has_target_entity(&#x27;x&#x27;),
            ),
        ),
    ),
    name=&#x27;anti_self_placement&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">no_redundant_repeated_picks</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Picking the same entity again fails unless that entity is explicitly reusable.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L161">test_regr/VLABenchAgentInterface/world_graph.py:161</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(transition(&#x27;t&#x27;), next_is_pick(&#x27;t&#x27;), next_has_entity(&#x27;t&#x27;)),
    orL(notL(target_previously_picked(&#x27;t&#x27;)), target_reusable(&#x27;t&#x27;)),
    name=&#x27;no_redundant_repeated_picks&#x27;,
)</code></pre></td>
    </tr>
    <tr><td><code>skill_argument__required</code></td><td>1</td><td>Supply each argument required by the selected skill.</td><td><a href="../world_graph.py">world_graph.py</a></td></tr>
    <tr><td><code>skill_argument__forbidden</code></td><td>1</td><td>Omit each argument forbidden by the selected skill.</td><td><a href="../world_graph.py">world_graph.py</a></td></tr>
  <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>operation_starts_subtask_pattern</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The first operation must begin a declared subtask or an explicitly permitted continuation. For example, a bare lift cannot start the default language.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L151">world_graph.py:151</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(operation(&#x27;x&#x27;), first_operation(&#x27;x&#x27;)),
    pattern_start_allowed(&#x27;x&#x27;),
    name=&#x27;operation_starts_subtask_pattern&#x27;,
)</code></pre></td></tr>
<tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code>plan_completes_subtask_pattern</code></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The final progress state must permit EOS. A lone pick is incomplete; an empty plan is accepted only when the context explicitly permits it.</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L153">world_graph.py:153</a></td></tr>
<tr data-constraint-example="true"><td colspan="4" style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    plan(&#x27;episode&#x27;),
    pattern_complete(&#x27;episode&#x27;),
    name=&#x27;plan_completes_subtask_pattern&#x27;,
)</code></pre></td></tr>
</tbody>
</table>

The [skill schema](../world_graph.py#L165) groups skills by the roles they require or forbid. Optional roles belong to neither group. For each mode the graph builds one formula from the two role groups. Each skill group below stands for a disjunction of skill predicates expanded at graph construction.

```python
ifL(operation('op'),
    notL(orL(andL(requires_entity('op'), notL(has_target_entity('op'))),
             andL(requires_container('op'), notL(has_target_container('op'))))),
    name='skill_argument__required'
)

ifL(operation('op'),
    notL(orL(andL(forbids_entity('op'), has_target_entity('op')),
             andL(forbids_container('op'), has_target_container('op')))),
    name='skill_argument__forbidden'
)
```


In particular, `place`, `insert`, and `pour` refer to the destination; their manipulated subject is carried by state. `push` has an optional destination and no explicit subject role. Optional does not mean arbitrary: a supplied value must still be usable. The composite schema formula is at [test_regr/VLABenchAgentInterface/world_graph.py:118](../world_graph.py#L118).

### How transition observations are obtained

`transition` is the fixed operation-transition concept, with links to its current and following operations. A tested plan creates a separate instance for each adjacent pair. `allowed_transition('t')` is observed by advancing the compiled progress state through the following operation. It therefore depends on the preceding subtask progress, not only on the two skill names.

`pattern_runtime.py` projects the actual generation formulas onto skill labels by existentially hiding argument/object labels. It retains ambiguous progress alternatives and uses legal EOS boundaries for completion. There is no second hand-written skill-pair grammar. Standalone structural compilations are cached; each subsequent operation advances with a DFA lookup. With a bound policy, verification reuses that policy's projection, including its declared limits and continuation language.

Both DataNode verification and decoding consume these progress observations. Decoding no longer supplies an unconditional true flag. Start and completion constraints cover invalid first operations, incomplete final subtasks, single-operation plans, and empty plans. The completion observation is independent of argument-pointer validity; schema and scene constraints diagnose those errors separately. After an invalid prefix, later transitions remain unreachable rather than silently restarting a subtask.

The grammar and the active world groups contain 43 declarations at the task level. Grouping skill checks changes partial diagnostic scores for invalid plans. Hard acceptance still requires every applicable rule to hold.

## Scene world families: seven logical constraints

Each rule is one logical constraint using `ifL` as its outermost operator, first active at `scene`; all seven remain active at higher levels.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 26%;">
    <col style="width: 9%;">
    <col style="width: 38%;">
    <col style="width: 27%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="26%" style="width: 26%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule name</th>
      <th scope="col" width="9%" style="width: 9%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th>
      <th scope="col" width="38%" style="width: 38%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example and meaning</th>
      <th scope="col" width="27%" style="width: 27%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">operation_pointer_is_valid</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A supplied <code style="white-space: normal; overflow-wrap: anywhere;">obj:7</code> must resolve in the entity table, even if that label is in the generation vocabulary.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L233">test_regr/VLABenchAgentInterface/world_graph.py:233</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    operation(&#x27;x&#x27;),
    andL(
        ifL(has_target_entity(&#x27;x&#x27;), entity_resolves(&#x27;x&#x27;)),
        ifL(has_target_container(&#x27;x&#x27;), container_resolves(&#x27;x&#x27;)),
    ),
    name=&#x27;operation_pointer_is_valid&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">button_entity_requires_press_skill</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">An operation targeting an entity classified as a button must use <code style="white-space: normal; overflow-wrap: anywhere;">press</code>.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L238">test_regr/VLABenchAgentInterface/world_graph.py:238</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    orL(entity_is_button(&#x27;x&#x27;), container_is_button(&#x27;x&#x27;)),
    press(&#x27;x&#x27;),
    name=&#x27;button_entity_requires_press_skill&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">press_requires_button_target</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">press</code> directed at an ordinary nonbutton object fails.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L239">test_regr/VLABenchAgentInterface/world_graph.py:239</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    press(&#x27;x&#x27;),
    orL(entity_is_button(&#x27;x&#x27;), container_is_button(&#x27;x&#x27;)),
    name=&#x27;press_requires_button_target&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">pick_excludes_static_fixtures</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Picking a static fixture fails.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L240">test_regr/VLABenchAgentInterface/world_graph.py:240</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    pick(&#x27;x&#x27;),
    notL(entity_is_static_fixture(&#x27;x&#x27;)),
    name=&#x27;pick_excludes_static_fixtures&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">container_destination_consistency</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">If the required destination is container A, placing into B fails.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L241">test_regr/VLABenchAgentInterface/world_graph.py:241</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(transition(&#x27;t&#x27;), next_has_destination(&#x27;t&#x27;), expected_destination_known(&#x27;t&#x27;)),
    destination_matches_expected(&#x27;t&#x27;),
    name=&#x27;container_destination_consistency&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">open_before_enclosed_placement</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A known closed enclosed destination must have been opened before placement. With no explicit planning facts the legacy closed-world fallback applies; unknown open/closed status with explicit facts does not become known closed.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_graph.py#L248">test_regr/VLABenchAgentInterface/world_graph.py:248</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(
        transition(&#x27;t&#x27;),
        next_is_placement(&#x27;t&#x27;),
        next_has_destination(&#x27;t&#x27;),
        destination_is_enclosed(&#x27;t&#x27;),
        orL(
            notL(planning_facts_supplied(&#x27;t&#x27;)),
            open_observed_false(&#x27;t&#x27;),
            closed_observed_true(&#x27;t&#x27;),
        ),
    ),
    destination_was_opened(&#x27;t&#x27;),
    name=&#x27;open_before_enclosed_placement&#x27;,
)</code></pre></td>
    </tr>
    <tr><td><code>observation_supported_references</code></td><td>1</td><td>When a complete visibility list is available, both supplied references must have been visible initially.</td><td><a href="../world_graph.py#L229">world_graph.py</a></td></tr>
  </tbody>
</table>

## Task world families: 16 logical constraints

All families in this section first become active at **`task`**, whatever the task identity or observation mode. Each named rule is one logical constraint using `ifL` as its outermost operator. Task identity comes from the selected ablation level, not from the rule's name.

### Caller/request rules: four logical constraints

These rules combine explicitly supplied request facts. When a request omits a restriction, its observation adapter supplies the corresponding neutral condition.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 25%;">
    <col style="width: 9%;">
    <col style="width: 39%;">
    <col style="width: 27%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="25%" style="width: 25%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Rule name</th>
      <th scope="col" width="9%" style="width: 9%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th>
      <th scope="col" width="39%" style="width: 39%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example and meaning</th>
      <th scope="col" width="27%" style="width: 27%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Definition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task_skill_sequence</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">For requested sequence <code style="white-space: normal; overflow-wrap: anywhere;">[pick, place]</code>, <code style="white-space: normal; overflow-wrap: anywhere;">pour</code> at index 1 fails. If a cycle is also supplied, both sequence and cycle must permit the chosen skill.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/task_lcs.py#L80">test_regr/VLABenchAgentInterface/knowledge/task_lcs.py:80</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(operation(&#x27;x&#x27;), choosing_skill(&#x27;x&#x27;)),
    orL(
        *(
            andL(
                skill_concept(&#x27;x&#x27;),
                requested_sequence_allows[skill_name](&#x27;x&#x27;),
                requested_cycle_allows[skill_name](&#x27;x&#x27;),
            )
            for skill_name, skill_concept in skill_concepts.items()
        ),
    ),
    name=&#x27;task_skill_sequence&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task_initial_target</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">When a request specifies entity A as the initial target, starting on entity B fails.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/task_lcs.py#L84">test_regr/VLABenchAgentInterface/knowledge/task_lcs.py:84</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(
        operation(&#x27;x&#x27;),
        request_initial_target_known(&#x27;x&#x27;),
        request_first_operation(&#x27;x&#x27;),
    ),
    request_target_matches(&#x27;x&#x27;),
    name=&#x27;task_initial_target&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">task_sequence_completion</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">EOS before the requested sequence or cycle is complete fails.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/task_lcs.py#L86">test_regr/VLABenchAgentInterface/knowledge/task_lcs.py:86</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(operation(&#x27;x&#x27;), final_operation(&#x27;x&#x27;)),
    andL(request_sequence_complete(&#x27;x&#x27;), request_cycle_complete(&#x27;x&#x27;)),
    name=&#x27;task_sequence_completion&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">composite_subgoal_completion</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A request for at least three operations including <code style="white-space: normal; overflow-wrap: anywhere;">push</code> cannot finish after two operations or without <code style="white-space: normal; overflow-wrap: anywhere;">push</code>. Unsupported required skills also fail.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/task_lcs.py#L95">test_regr/VLABenchAgentInterface/knowledge/task_lcs.py:95</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(operation(&#x27;x&#x27;), final_operation(&#x27;x&#x27;)),
    andL(
        request_minimum_complete(&#x27;x&#x27;),
        request_required_skills_supported(&#x27;x&#x27;),
        *(
            ifL(
                requested_skill_requirements[skill_name](&#x27;x&#x27;),
                skill_history[skill_name](&#x27;x&#x27;),
            )
            for skill_name in skill_concepts
        ),
    ),
    name=&#x27;composite_subgoal_completion&#x27;,
)</code></pre></td>
    </tr>
  </tbody>
</table>

### Task defaults and obligations: four logical constraints

[TaskConcepts](../knowledge/task_lcs.py) binds the task and interface to the [task tables](../knowledge/tables.py) selected for the graph. The standalone and joint planners use the same bindings during decoding and verification. Excluded tasks contribute no default facts.

| Rule | Requirement |
|---|---|
| `task__default__skill_sequence` | When a default sequence applies, the chosen skill must match the entry at this position. No skill is permitted beyond the last entry. |
| `task__default__completion` | A plan with a default sequence must end exactly at its last position. |
| `task__minimum_length` | At completion, the operation count must meet the minimum in the complex task schema. |
| `task__required_skills` | At completion, the history must contain every skill required by the complex task schema. |

An explicit sequence overrides the first two rules. The two obligations still apply independently. For example, a cooking plan must contain at least four operations and include both pick and place. A longer plan with no placement still fails the required-skills rule. The four caller/request rules above check any additional requirements supplied for the episode.

### Grounded requirement families: eight logical constraints

VLABench uses the detailed requirement-node branch. Destination, affordance, compatibility, milestone order, goal completion, and preservation share the same logical structure, shown here for affordance:

```python
ifL(
    andL(affordance_required('r'), observation_known('r')),
    required_fact_holds('r'),
    name='grounded__affordance',
)
```

One logical constraint is declared for each family; each supplied required fact has its own requirement node/event. A known false fact violates the rule even when another fact is unknown. Unknown facts have `known=False`; they are not asserted satisfied and are reported as incomplete evidence. Absence of supplied physical requirements does not invent simulator facts.

The eight logical constraints are instantiated at [domiknows/embodiedAgent/world.py:67](../../../domiknows/embodiedAgent/world.py#L67). Family meanings are declared at [domiknows/generation/grounded.py:16](../../../domiknows/generation/grounded.py#L16). Holding and capacity use the expanded formulas below.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 25%;">
    <col style="width: 9%;">
    <col style="width: 40%;">
    <col style="width: 26%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="25%" style="width: 25%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Exact rule name</th>
      <th scope="col" width="9%" style="width: 9%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Logical constraints</th>
      <th scope="col" width="40%" style="width: 40%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Example of a violation when applicable/known</th>
      <th scope="col" width="26%" style="width: 26%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Formula definition</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__destination</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A supplied required destination is A, but the operation targets B.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L67">domiknows/embodiedAgent/world.py:67</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(destination_required(&#x27;r&#x27;), observation_known(&#x27;r&#x27;)),
    required_fact_holds(&#x27;r&#x27;),
    name=&#x27;grounded__destination&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__holding</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The observed hand is empty when a nonidempotent manipulation requires holding the subject.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L57">domiknows/embodiedAgent/world.py:57</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(
        holding_required(&#x27;r&#x27;),
        orL(operation_is_idempotent(&#x27;r&#x27;), hand_state_known(&#x27;r&#x27;)),
    ),
    orL(
        operation_is_idempotent(&#x27;r&#x27;),
        andL(
            object_is_held(&#x27;r&#x27;),
            orL(subject_unspecified(&#x27;r&#x27;), held_object_matches_subject(&#x27;r&#x27;)),
        ),
    ),
    name=&#x27;grounded__holding&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__capacity</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A grasp is attempted with zero hand capacity, or with a different object already held.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L61">domiknows/embodiedAgent/world.py:61</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(
        capacity_required(&#x27;r&#x27;),
        andL(
            hand_capacity_known(&#x27;r&#x27;),
            orL(hand_capacity_is_zero(&#x27;r&#x27;), hand_state_known(&#x27;r&#x27;)),
        ),
    ),
    andL(
        hand_capacity_is_positive(&#x27;r&#x27;),
        notL(
            andL(
                hand_state_known(&#x27;r&#x27;),
                object_is_held(&#x27;r&#x27;),
                notL(held_object_matches_subject(&#x27;r&#x27;)),
            ),
        ),
    ),
    name=&#x27;grounded__capacity&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__affordance</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A required grasp capability/precondition is known false, or a measured selection requirement fails.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L67">domiknows/embodiedAgent/world.py:67</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(affordance_required(&#x27;r&#x27;), observation_known(&#x27;r&#x27;)),
    required_fact_holds(&#x27;r&#x27;),
    name=&#x27;grounded__affordance&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__compatibility</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">The subject/destination pair or container is explicitly incompatible.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L67">domiknows/embodiedAgent/world.py:67</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(compatibility_required(&#x27;r&#x27;), observation_known(&#x27;r&#x27;)),
    required_fact_holds(&#x27;r&#x27;),
    name=&#x27;grounded__compatibility&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__milestone_order</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">A required predecessor milestone is known incomplete.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L67">domiknows/embodiedAgent/world.py:67</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(milestone_order_required(&#x27;r&#x27;), observation_known(&#x27;r&#x27;)),
    required_fact_holds(&#x27;r&#x27;),
    name=&#x27;grounded__milestone_order&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__goal_completion</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">EOS is attempted while a supplied goal or required milestone is known incomplete.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L67">domiknows/embodiedAgent/world.py:67</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(goal_completion_required(&#x27;r&#x27;), observation_known(&#x27;r&#x27;)),
    required_fact_holds(&#x27;r&#x27;),
    name=&#x27;grounded__goal_completion&#x27;,
)</code></pre></td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><code style="white-space: normal; overflow-wrap: anywhere;">grounded__preservation</code></td>
      <td style="text-align: right; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">1</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">An operation violates a supplied protected-entity condition or invariant.</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/embodiedAgent/world.py#L67">domiknows/embodiedAgent/world.py:67</a></td>
    </tr>
    <tr data-constraint-example="true">
      <td colspan="4" style="text-align: left; vertical-align: top; padding: 0.35em 0.65em 0.85em; overflow-wrap: anywhere;"><strong>DomiKnowS formula</strong><pre style="white-space: pre-wrap; overflow-wrap: anywhere; margin: 0.5em 0; line-height: 1.45;"><code>ifL(
    andL(preservation_required(&#x27;r&#x27;), observation_known(&#x27;r&#x27;)),
    required_fact_holds(&#x27;r&#x27;),
    name=&#x27;grounded__preservation&#x27;,
)</code></pre></td>
    </tr>
  </tbody>
</table>

For a holding requirement, the expanded formula is:

```text
family AND (idempotent OR hand_known)
    -> idempotent OR (held_exists AND (subject_unspecified OR held_matches_subject))
```

For a capacity requirement:

```text
family AND capacity_known AND (capacity_zero OR hand_known)
    -> capacity_positive AND NOT (hand_known AND held_exists AND NOT held_matches_subject)
```

A zero-capacity hand is therefore rejected even if occupancy is unknown. Holding/capacity formulas consume the explicit Boolean observations; other physical/numeric requirements consume separately grounded comparisons. The legacy operation/episode `applicable/satisfied` concepts are retained for custom rules and other adapters. The legacy `detailed=False` branch is not an additional set of VLABench default rules and is excluded from these counts.

## Where declarations end and execution begins

The following modules supply data, compile formulas, or evaluate them; their helper/runtime classes are not additional logical-constraint operator classes.

<table style="width: 100%; table-layout: fixed; border-collapse: collapse;">
  <colgroup>
    <col style="width: 24%;">
    <col style="width: 36%;">
    <col style="width: 40%;">
  </colgroup>
  <thead>
    <tr>
      <th scope="col" width="24%" style="width: 24%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Responsibility</th>
      <th scope="col" width="36%" style="width: 36%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Source entry point</th>
      <th scope="col" width="40%" style="width: 40%; text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">What it contributes to the inventory</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Vocabulary, skill roles, subtask contracts</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_domain.py#L123">test_regr/VLABenchAgentInterface/world_domain.py:123</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Declarative data used by graph construction; no extra logical constraints.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Task sequence and obligation data</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/tables.py#L13">test_regr/VLABenchAgentInterface/knowledge/tables.py:13</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Facts for two sequence and two obligation constraints.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">World observation bindings</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../semantics.py#L208">test_regr/VLABenchAgentInterface/semantics.py:208</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Primitive facts and history observations; no extra logical constraints.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Task identity/position/request observations</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../knowledge/task_lcs.py#L170">test_regr/VLABenchAgentInterface/knowledge/task_lcs.py:170</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Groundings for declared task concepts; no extra logical constraints.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">World constraint compilation</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../constraint_compiler.py#L44">test_regr/VLABenchAgentInterface/constraint_compiler.py:44</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Compiles active declared LCs using concept bindings.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Generation compilation and context binding</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../generation_runtime.py#L84">test_regr/VLABenchAgentInterface/generation_runtime.py:84</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Compiles the grammar and world program; continuation grammars use the same declarations.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Requirement DataNodes</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_runtime.py#L26">test_regr/VLABenchAgentInterface/world_runtime.py:26</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Creates per-fact groundings; the number depends on supplied facts.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Plan materialization/verification</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../world_runtime.py#L234">test_regr/VLABenchAgentInterface/world_runtime.py:234</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Evaluates active world formulas on DataNodes.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Grounded numeric/state observations</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/generation/grounded_facts.py#L262">domiknows/generation/grounded_facts.py:262</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Supplies requirements, measurements, and symbolic state; no extra LC declarations.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Auxiliary grammar projection</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../../../domiknows/generation/dfa/auxiliary.py#L94">domiknows/generation/dfa/auxiliary.py:94</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Projects valid progress assignments onto tokens by reading formulas/relations; no extra knowledge rule family.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Causal (id-only) DFA</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/causal_dfa.py#L37">test_regr/VLABenchAgentInterface/official/causal_dfa.py:37</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Compiled id-only logical constraints for the <code style="white-space: normal; overflow-wrap: anywhere;">causal</code> level; three formulas in official/causal_graph.py and prefix observations in official/causal_dfa.py.</td>
    </tr>
    <tr>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Episode decoding knowledge DFA</td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../official/decoding_graph.py#L50">test_regr/VLABenchAgentInterface/official/decoding_graph.py:50</a>; <a href="../official/knowledge_dfa.py#L26">official/knowledge_dfa.py:26</a></td>
      <td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Declares the five episode formulas; the DFA grounds the model's answers, the named-pattern prefixes and the instruction candidates as observations and admits operations and plan endings through the compiled programs.</td>
    </tr>
  <tr><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Compiled subtask progress</td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;"><a href="../pattern_runtime.py#L110">pattern_runtime.py:110</a></td><td style="text-align: left; vertical-align: top; padding: 0.55em 0.65em; overflow-wrap: anywhere;">Cached skill projection of the generation formulas; supplies per-transition progress and start/completion observations.</td></tr>
</tbody>
</table>

The generation graph provides syntax and finite language membership. World verification checks operation/transition/requirement facts; it is not a direct token-stream EOS or argument-serialization verifier. The decoder combines both layers. Plain parsing checks, maximum decode-step policies, primitive numeric comparisons, and simulator execution are not counted as DomiKnowS logical constraints.

## Reference replay after generalization

Both planners used the default corrected density labels. Each replay passed the encoded reference through the contextual DFA, including the end token.

| Observation mode | Standalone accepted | Joint accepted |
|---|---:|---:|
| Visual (default) | 4,500 / 4,500 | 4,500 / 4,500 |
| Metadata-assisted | 4,400 / 4,500 | 4,400 / 4,500 |

Visual mode leaves the physical property choice to the vision model. The replay verifies that the DFA permits the reference plan. It does not measure the model's answer accuracy. In metadata-assisted mode both planners rejected exactly the 100 reflection episodes. Their saved mirror components lack reflectance values and button bindings, and no input measurement files are present. The earlier 82-rule physics implementation rejected the same 100 episodes in both planners.

## Checking and interpreting counts

The baseline has **8 grammar and 35 world constraints**. The world groups comprise 3 causal, 9 generic, 7 scene and 16 task rules. Adding the 3 separate official causal, 5 episode decoding, 15 physics and 26 complex rules gives **92 declarations** in the detailed inventory. The full inventory across profiles contains **134 declarations**.

Counts can change with custom task knowledge/excluded tasks, custom constraint builders, disabling default constraints, or changes that add or remove complete declared formulas. Changing entity vocabulary size, `max_operations`, or continuation data can change a formula's alternatives and limits without adding a logical constraint. Actual active groundings also depend on plan length, task guards, and supplied requirements. Source lines are the local snapshot cited here and can move after code edits.

These counts and examples preserve the tier meaning and historical-results caveat in [KNOWLEDGE_ABLATION.md](KNOWLEDGE_ABLATION.md). They do not rerun or revise its checkpoint evaluation results.
