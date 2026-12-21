"""Rebuild public EAI scene observations from an upstream checkout.

Pass the repository root at REVISION. Only the initial state, scene objects
and types are retained. No target state or action script is used.
"""
import ast
import json
from pathlib import Path
import re
import sys

REVISION = "531c62f8df2cb392bdf1907923c76da41cad4fe6"
OUTPUT = Path(__file__).resolve().parents[1] / "scenes"


def behavior(prompt):
    task = prompt.rsplit("Your task:", 1)[1]
    initial = task.split("initial environment state:", 1)[1].split("target environment state:", 1)[0]
    objects = task.split("interactable objects:", 1)[1].split("Please output", 1)[0]
    types = {}
    for line in objects.splitlines():
        if line.strip():
            obj = ast.literal_eval(line)
            types[obj["name"]] = obj["category"].replace(".", "_")
    facts = [ast.literal_eval(line) for line in initial.splitlines() if line.strip()]
    return {"types": types, "initial": facts}


def virtualhome(prompt, nodes):
    # The PDDL can collapse multiple instances into one class. Retain
    # individual states and capabilities for the task's public object list.
    objects = prompt.rsplit("Objects in the scene:", 1)[1].split("---", 1)[0]
    relevant = set(re.findall(r"id: (\d+),", objects))
    facts = []
    for key in sorted(relevant):
        name, states, properties = nodes[key]
        for prop in sorted(set(states + properties)):
            facts.append([prop.lower(), f"{name}_{key}"])
    current = prompt.rsplit("The current environment state is", 1)[1].split("---", 1)[0]
    for a, i, relation, b, j in re.findall(r"<(\w+)> \((\d+)\) is (\w+) to <(\w+)> \((\d+)\)", current):
        predicate = {"ON": "ontop", "NEAR": "nextto"}.get(relation, relation.lower())
        facts.append([predicate, f"{a}_{i}", f"{b}_{j}"])
    # The task list omits incidental landmarks. Validate these against
    # init_graph, where IDs below 1000 are shared across Scene 1.
    extra = [f"{n[0]}_{i}" for i, n in nodes.items() if 1000 <= int(i) < 2000 or (int(i) >= 2000 and i in relevant)]
    return {"extra": sorted(extra), "objects": sorted(f"{nodes[i][0]}_{i}" for i in relevant), "initial": facts}


def build(behavior_rows, virtualhome_rows, read_nodes):
    scenes = {row["identifier"]: behavior(row["llm_prompt"]) for row in behavior_rows}
    common = None
    for row in virtualhome_rows:
        key = row["identifier"]
        nodes = read_nodes(key)
        shared = sorted(f"{n[0]}_{i}" for i, n in nodes.items() if int(i) < 1000)
        if common is not None and shared != common:
            raise ValueError(f"Unexpected Scene 1 identifiers for {key}")
        common = shared
        scenes[key] = virtualhome(row["llm_prompt"], nodes)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    records = {"_scene1": common, **scenes}
    with (OUTPUT / "initial.jsonl").open("w", encoding="utf8", newline="\n") as out:
        for key in sorted(records):
            out.write(json.dumps([key, records[key]], separators=(",", ":")) + "\n")


if __name__ == "__main__":
    src = Path(sys.argv[1]) / "src"
    vh = src / "virtualhome_eval"
    graphs = (vh / "dataset/programs_processed_precond_nograb_morepreconds/init_and_final_graphs"
              / "TrimmedTestScene1_graph/results_intentions_march-13-18")

    def read_nodes(key):
        graph = json.loads((graphs / f"file{key}.json").read_text(encoding="utf8"))["init_graph"]
        return {str(n["id"]): [n["class_name"], n["states"], n["properties"]]
                for n in graph["nodes"]}

    def prompts(root):
        return json.loads((root / "prompts/helm_prompts.json").read_text(encoding="utf8"))

    build(prompts(src / "behavior_eval/evaluation/action_sequencing/resources"),
          prompts(vh / "evaluation/action_sequencing"), read_nodes)
    (OUTPUT / "LICENSE").write_bytes((src.parent / "LICENSE").read_bytes())
