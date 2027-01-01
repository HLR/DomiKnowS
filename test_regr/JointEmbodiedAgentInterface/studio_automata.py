"""Generate the bounded Agent Studio examples from the joint domain policies."""
import argparse
import json
from pathlib import Path

from domiknows.embodiedAgent import EmbodiedAgent
from domiknows.embodiedAgent.examples.delivery_replay import explore_branches
from domiknows.generation import DFA, DiscreteHMM
from test_regr.EmbodiedAgentInterface.dataset import dummy_dataset
from test_regr.JointEmbodiedAgentInterface.world_graph import build_joint_runtime, build_joint_world_graph
from domiknows.generation.dfa.vocabulary import TokenVocabulary


def runtime():
    rows = dummy_dataset(max_steps=7)

    def collect(key):
        return sorted({token for row in rows for token in row[key]})

    return build_joint_runtime(
        build_joint_world_graph("studio_tasks"),
        TokenVocabulary(rows[0]["generation_vocab"], eos_token="<eos>"),
        max_eai_steps=7, eai_object_tokens=collect("object_tokens"),
        eai_action_tokens=collect("action_requires_object_tokens"),
        eai_action_sequence_tokens=collect("action_tokens"),
        eai_openable_object_tokens=collect("openable_object_tokens"),
        max_vlabench_entities=3, max_vlabench_operations=3,
    )

UI = Path(__file__).resolve().parents[2] / "domiknows/embodiedAgent/agent_studio/ui"
LIMIT = 3

# Grounded operation names, native token sequences and independent task requirements.
TASKS = [
    ("eai", "Turn on the light", "Open the cabinet before switching on the light.",
     dict(entities=("cabinet_1", "light_1", "sofa_1"), tl_goal="switchon(light_1)"),
     {"open_cabinet": "open cabinet_1", "switch_light": "switch_on light_1",
      "open_light": "open light_1", "walk_sofa": "walk sofa_1"}),
    ("eai", "Set the table", "Grasp the plate, then place it on the table.",
     dict(entities=("plate_1", "table_1", "sofa_1"), tl_goal="ontop(plate_1,table_1)"),
     {"grasp_plate": "right_grasp plate_1", "place_table": "right_place_on_top table_1",
      "open_plate": "open plate_1", "walk_sofa": "walk sofa_1"}),
    ("vlabench", "Sort fruit", "Pick the apple and put it in the bowl.",
     dict(entities=("apple", "pear", "bowl"), planning_facts={"destinations": {"apple": "bowl"}}),
     {"pick_apple": "skill:pick arg:target_entity_name obj:0",
      "place_bowl": "skill:place arg:target_container_name obj:2",
      "place_pear": "skill:place arg:target_container_name obj:1",
      "pick_pear": "skill:pick arg:target_entity_name obj:1"}),
    ("vlabench", "Select painting", "Press button 1 to select its painting.",
     dict(task="select_painting", entities=("table", "button1", "button2")),
     {"press_button1": "skill:press arg:target_entity_name obj:1",
      "press_button2": "skill:press arg:target_entity_name obj:2",
      "press_table": "skill:press arg:target_entity_name obj:0",
      "pick_button1": "skill:pick arg:target_entity_name obj:1"}),
]


def operation_dfa(policy, vocab, actions):
    """Collapse complete operations, retaining native states and EOS checks."""
    states = [policy.start_state]
    queue = [(0, 0)]
    edges, rejected, accepting = {}, {}, set()
    for i, depth in queue:
        end = policy.step(states[i], vocab.eos_label)
        if end is not None and policy.is_accepting(end):
            accepting.add(i)
        if depth == LIMIT:
            continue
        for action, tokens in actions.items():
            state = states[i]
            for token in tokens.split():
                state = policy.step(state, vocab.label_for_token(token))
                if state is None or state.grammar in policy.base_dfa.dead_states:
                    rejected[i, action] = token
                    break
            else:
                if state not in states:
                    queue.append((len(states), depth + 1))
                    states.append(state)
                edges[i, action] = states.index(state)
    return DFA(frozenset(range(len(states))), frozenset(actions), edges, 0, frozenset(accepting)), rejected


def example(joint, domain, name, goal, scene, tokens):
    vocab = getattr(joint, domain + "_vocabulary")
    dfa, rejected = operation_dfa(joint.dfa_for(domain, scene), vocab, tokens)
    actions = {key: {} for key in tokens}
    first, second, *_ = tokens
    single = scene.get("task") == "select_painting"
    finish = first if single else second
    actions[finish] = {"effects": {"done": True}}
    rules = {"finish": f"eventuallyL(did_{finish}('op'))"}
    if not single:
        actions[first] = {"effects": {"ready": True}}
        rules["order"] = f"alwaysL(ifL(did_{second}('op'), ready('op')))"
        rules["follow_up"] = f"responseL(did_{first}('op'), did_{second}('op'))"
    facts = dict(ready=False, done=False)
    agent = EmbodiedAgent.from_config(dict(
        predicates=list(facts), actions=actions, goal={"done": True}, temporal=rules,
        executor="symbolic", max_tokens=LIMIT,
    ))
    parameters = dict(transition=[[.32, .68], [.14, .86]],
                      emission=[[.45, .29, .16, .10], [.11, .65, .09, .15]],
                      initial=[.85, .15], symbols=list(actions))
    hmm = DiscreteHMM(**parameters)
    monitors = []
    with agent.episode(facts, hmm=hmm, action_dfa=dfa) as ep:
        def snapshot(state, world):
            if state.temporal not in monitors:
                monitors.append(state.temporal)
            return dict(belief=state.belief, dfa=state.dfa, monitor=monitors.index(state.temporal),
                        pending=sorted(state.temporal.pending), facts=world,
                        complete=ep.goal(world) and ep.product.finish(state).accepted)

        nodes = explore_branches(ep, hmm, facts, snapshot, monitors)
        for node in nodes.values():
            for choice in node["choices"]:
                if choice["dfa"] is None:
                    choice["rejectedToken"] = rejected[node["state"]["dfa"], choice["action"]]
        accepting = ep.product.program.automaton.accepting_states
        monitor_data = [dict(pending=sorted(m.pending), accepting=m in accepting) for m in monitors]
    if not nodes[""]["plan"]:
        raise ValueError(f"No solution for {name}")
    return dict(domain=domain, name=name, goal=goal, scene=scene, tokens=tokens, rules=rules, hmm=parameters,
                budget=LIMIT, nodes=nodes, monitors=monitor_data, accepting=sorted(dfa.accepting_states))


def generate():
    joint = runtime()
    return [example(joint, *spec) for spec in TASKS]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    data = json.dumps(generate(), allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (UI / "automata.json").write_text(data + "\n", encoding="utf-8")
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        page = (UI / "automata.html").read_text(encoding="utf-8")
        args.html.write_text(page.replace("/*TASKS*/", data), encoding="utf-8")
