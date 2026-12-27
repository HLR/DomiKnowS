"""Audit top-level named VLABench rules in the two reviews, across profiles."""
import json
from pathlib import Path
from test_regr.VLABenchAgentInterface.articulation import build_articulation_knowledge
from test_regr.VLABenchAgentInterface.constraint_compiler import compile_world_constraints
from test_regr.VLABenchAgentInterface.world_graph import build_vlabench_world_graph
from test_regr.VLABenchAgentInterface.official.causal_graph import build_causal_graph
from test_regr.VLABenchAgentInterface.official.decoding_graph import build_decoding_graph
from test_regr.VLABenchAgentInterface.official.selection_graph import build_selection_graph
from test_regr.VLABenchAgentInterface.knowledge.complex_lcs import build_complex_knowledge
from test_regr.VLABenchAgentInterface.knowledge.physics_lcs import build_physics_knowledge
from test_regr.VLABenchAgentInterface.knowledge.poker_lcs import build_poker_knowledge
from test_regr.VLABenchAgentInterface.knowledge.research_lcs import build_research_knowledge
from test_regr.VLABenchAgentInterface.test.test_native_grammar_lcs import benchmark_grammar, compile_plan_language

directory = Path(__file__).parent
prior = json.loads((directory.parent / "replay_document_bindings_20261225/inventory.json").read_text())
vocab, graph, generation = benchmark_grammar()
compile_plan_language(graph, generation, vocab)
grammar = {lc.name for lc in graph.logicalConstrains.values()}
groups = {"grammar": [prior[f"vla{i}"][0] for i in range(1,9)]}
assert set(groups["grammar"]) <= grammar
profiles = ("task", "causal", "official", "scene")
groups["world"] = sorted({r.name for level in profiles for r in compile_world_constraints(
    build_vlabench_world_graph("review_" + level, knowledge_level=level)).rules})
for name, program in (("causal", build_causal_graph().compile()),
                      ("episode", build_decoding_graph().compile()),
                      ("selection", build_selection_graph().program)):
    groups[name] = [r.name for r in program.rules]
for name, build in (("complex", build_complex_knowledge), ("articulation", build_articulation_knowledge),
                    ("physics", build_physics_knowledge), ("poker", build_poker_knowledge),
                    ("research", build_research_knowledge)):
    groups[name] = list(build()._compiled()["enforce"])
print({k:len(v) for k,v in groups.items()})
print(sum(map(len,groups.values())))
(directory / "inventory.json").write_text(json.dumps(groups, indent=2))
assert sum(map(len,groups.values())) == 78
