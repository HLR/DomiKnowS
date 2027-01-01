"""Cross-check the packaged Studio examples against the joint runtime."""
import json
import math

import pytest

from ..studio_automata import UI, generate


@pytest.fixture(scope="module")
def tasks():
    data = generate()
    assert json.loads(json.dumps(data)) == json.loads((UI / "automata.json").read_text(encoding="utf-8"))
    return data


def test_domain_counterexamples(tasks):
    light, table, fruit, painting = tasks
    early = light["nodes"][""]["choices"][1]
    assert early["dfa"] is not None and early["monitor"] is None
    assert early["target"] is None and early["conditional"] == 0
    assert table["nodes"][""]["plan"] == ["grasp_plate", "place_table"]
    assert table["nodes"]["0"]["state"]["pending"]
    assert fruit["nodes"]["0"]["choices"][2]["rejectedToken"] == "obj:1"
    assert fruit["nodes"]["3"]["plan"] is None
    assert painting["nodes"][""]["choices"][2]["rejectedToken"] == "obj:0"
    assert not painting["nodes"]["1"]["state"]["complete"]


def test_best_suffix_and_product_edges(tasks):
    for task in tasks:
        scores = {}
        for path, node in reversed(task["nodes"].items()):
            choices = node["choices"]
            candidates = {}
            for c in choices:
                if c["blocked"]:
                    assert c["conditional"] == 0 and c["target"] is None
                    continue
                target = task["nodes"][c["target"]]
                state = target["state"]
                assert (c["dfa"], c["monitor"]) == (state["dfa"], state["monitor"])
                assert c["prediction"] == pytest.approx(state["belief"])
                if target["plan"] is not None:
                    candidates[c["action"]] = c["probability"] * scores[c["target"]]
            if any(not c["blocked"] for c in choices):
                assert math.isclose(sum(c["conditional"] for c in choices), 1)
            if node["state"]["complete"]:
                assert not node["state"]["pending"]
                assert node["state"]["dfa"] in task["accepting"]
                assert node["plan"] == []
                scores[path] = 1
            elif candidates:
                winner = node["plan"][0]
                scores[path] = max(candidates.values())
                assert candidates[winner] == pytest.approx(scores[path])
                child = next(c["target"] for c in choices if c["action"] == winner)
                assert node["plan"][1:] == task["nodes"][child]["plan"]
            else:
                assert node["plan"] is None
