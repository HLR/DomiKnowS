"""Compile the two numbered inventories under the profiles that declare each rule."""
import ast
import json
from pathlib import Path
from test_regr.EmbodiedAgentInterface.graph import create_generation_graph
from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph
from test_regr.EmbodiedAgentInterface.utils import goal_constraints, task_knowledge, state_effects
from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import compile_world_constraints as eai_world
from test_regr.VLABenchAgentInterface.world_graph import build_vlabench_world_graph
from test_regr.VLABenchAgentInterface.constraint_compiler import compile_world_constraints as vla_world
from test_regr.VLABenchAgentInterface.official.causal_graph import build_causal_graph
from test_regr.VLABenchAgentInterface.official.decoding_graph import build_decoding_graph
from test_regr.VLABenchAgentInterface.articulation import build_articulation_knowledge
from test_regr.VLABenchAgentInterface.test.test_native_grammar_lcs import benchmark_grammar, compile_plan_language
from test_regr.JointEmbodiedAgentInterface.world_graph import build_joint_world_graph
from domiknows.generation import constraints_to_dfa_from_graph, bind_contextual_dfa

root = Path(__file__).parent
rows = json.loads((root / "forms.json").read_text(encoding="utf-8-sig"))
assert len(rows) == 195
inventory = {}
def record(key, program):
    inventory[key] = {r.name:r.expression for r in program.rules}

graph, bundle = create_generation_graph(
    max_steps=8, vocab=["<eos>", "open", "sleep", "clean", "door"],
    object_tokens=["door"], action_tokens=["open"], action_sequence_tokens=["open", "sleep", "clean"],
    action_object_constraint_tokens={"open":["door"]}, required_tokens={"open":2}, forbidden_tokens=["clean"])
base = constraints_to_dfa_from_graph(graph, bundle, on_unsupported="raise", minimize=False)
def accepted(tokens, entities):
    dfa = bind_contextual_dfa(base, graph, {"generation_entity_types":entities, "semantic_action_permissions":["clean"]})
    return dfa.accepts([bundle.vocabulary.label_for_token(t) for t in tokens.split()])
assert accepted("open door open door <eos>", ["door"])
assert not accepted("open door open door <eos>", ["cup"])
assert not accepted("open door <eos>", ["door"])
assert not accepted("open door open door clean <eos>", ["door"])
inventory["eai grammar"] = {lc.name:type(lc).__name__ for lc in graph.logicalConstrains.values()}
record("eai world", eai_world(build_eai_world_graph("inventory_eai", include_default_constraints=True)))
record("effects", state_effects.state_effect_program())
assert "legacy_unbound_placement" not in {r.name for r in state_effects.state_effect_program(include_legacy=False).rules}
record("task", task_knowledge._task_program())
for op in ("not","and","or","forall","exists","forn","temporal_witness"):
    record(op, goal_constraints._operator_program(op, 1 if op=="not" else 2, int(op=="forn")))
vocab, graph, generation = benchmark_grammar()
compile_plan_language(graph, generation, vocab)
inventory["vla grammar"] = {lc.name:type(lc).__name__ for lc in graph.logicalConstrains.values()}
record("causal", build_causal_graph().compile())
record("official", build_decoding_graph().compile())
inventory["articulation"] = {k:v.rules[0].expression for k,v in build_articulation_knowledge()._compiled()["enforce"].items()}
for level in ("task","causal","official","scene"):
    record("vla "+level, vla_world(build_vlabench_world_graph("inventory_"+level, knowledge_level=level)))
joint = build_joint_world_graph("inventory_joint")
for label, standalone, program in [("eai", "eai world", eai_world(joint.eai)),
                                   ("vla","vla task",vla_world(joint.vlabench))]:
    record("joint "+label, program)
    assert inventory[standalone].keys() == inventory["joint "+label].keys()
    print(label, len(inventory[standalone]), "identical world rules")
    for name in inventory[standalone].keys() & inventory["joint "+label].keys():
        assert inventory[standalone][name] == inventory["joint "+label][name], name
inventory["finite checks"] = json.loads((root/"truth_checks.json").read_text())
(root / "programs.json").write_text(json.dumps(inventory))
coverage = {}
for doc,n,english,s in rows:
    rule=ast.parse(s,mode="eval").body
    assert english.startswith(str(n)+". ") and english.endswith(".")
    if doc==1:
        continue
    name=next(k.value.value for k in rule.keywords if k.arg=="name")
    keys=[key for key, items in inventory.items() if name in items]
    if doc==0 and n in (9,10,11,15,16,17,18,19,104):
        keys=[key for key in keys if key==("causal" if n<=11 else "official")]
    elif doc==0:
        keys=[key for key in keys if key not in ("causal","official","eai world","joint eai")]
    else:
        keys=[key for key in keys if not key.startswith("vla ") and key!="joint vla"]
    if n<=8:
        assert inventory[keys[0]][name]==rule.func.id, (doc,n,name)
    if not keys: print("missing",doc,n,name)
    coverage[("eai" if doc else "vla")+str(n)]=[name,keys]
(root/"inventory.json").write_text(json.dumps(coverage,indent=2))
assert len(coverage)==178 and all(k for name,k in coverage.values())
print("All 178 numbered declarations found")
