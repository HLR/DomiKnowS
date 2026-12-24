from unittest.mock import Mock

from test_regr.EmbodiedAgentInterface.dataset import _correct_behavior_reference
from test_regr.EmbodiedAgentInterface.utils.virtualhome_replay import candidates, replay


def test_mail_reference_is_aligned_to_native_adjacency_only():
    goal = (
        "forall x0. (not envelope_n_01(x0) or (touching(x0, envelope.143) or touching(x0, envelope.144) "
        "or touching(x0, envelope.145) or touching(x0, envelope.146))) and "
        "forall x0. (not newspaper_n_03(x0) or (touching(x0, newspaper.147) or touching(x0, newspaper.148) "
        "or touching(x0, newspaper.149) or touching(x0, newspaper.150)))"
    )
    actions = []
    for kind, base in (("envelope", 143), ("newspaper", 147)):
        target = 146 if base == 143 else 148
        for i in range(base, base + 4):
            if i != target:
                hand = "LEFT" if i in (144, 149) else "RIGHT"
                actions.extend([dict(action=hand + "_GRASP", object=f"{kind}_{i}"),
                                dict(action=hand + "_PLACE_ONTOP", object=f"{kind}_{target}")])
    row = dict(task_id="sorting_mail_0_Wainscott_0_int_1_2021-10-26_14-38-16",
               tl_goal=goal, action_trajectory=actions)
    fixed = _correct_behavior_reference(row)
    assert fixed["tl_goal"].count("nextto(") == 8
    assert sum(a["action"].endswith("_NEXTTO") for a in fixed["action_trajectory"]) == 6
    assert _correct_behavior_reference(fixed) == fixed
    assert _correct_behavior_reference(dict(row, task_id="other"))["tl_goal"] == goal
    assert _correct_behavior_reference(dict(row, tl_goal="custom"))["action_trajectory"] == actions
    assert _correct_behavior_reference(dict(row, action_trajectory=[]))["action_trajectory"] == []
    assert actions[1]["action"] == "RIGHT_PLACE_ONTOP"


def scene():
    return dict(nodes=[dict(id=i, class_name=n, states=[]) for i, n in
                       [(65, "character"), (37, "toilet"), (2000, "floor_lamp")]],
                edges=[dict(from_id=65, to_id=2000, relation_type="CLOSE")])


def test_reconstruction_preserves_references_and_tracks_assumptions():
    g = scene()
    assert not list(candidates("180_2", g, {2000}, {"floorlamp"}))
    choices = list(candidates("180_2", g, {37}, {"floorlamp"}))
    assert len(choices) == 2
    assert choices[0][0]["edges"] == []
    assert choices[1][1:] == ([2000], [(65, 37)])
    assert len(g["nodes"]) == 3 and g["edges"][0]["relation_type"] == "CLOSE"


def test_only_execute_verified_scene_and_require_explicit_opt_in():
    client = Mock()
    bad = False, {"missing_prefabs": ["floorlamp"]}
    client.expand_scene.return_value = bad
    script = "[FIND] <toilet> (1.37)"
    assert replay(client, "other", scene(), script)["status"] == "scene_incomplete"
    assert client.expand_scene.call_count == 1
    client.expand_scene.side_effect = [bad, (True, {})]
    client.environment_graph.return_value = True, scene()
    replay(client, "other", scene(), script, allow_modified=True)
    client.render_script.assert_not_called()
    client.expand_scene.side_effect = [bad, (True, {})]
    client.environment_graph.return_value = True, dict(nodes=scene()["nodes"][:2], edges=[])
    client.render_script.return_value = True, None
    result = replay(client, "other", scene(), script, allow_modified=True)
    assert result["modified"] and result["status"] == "completed"
    assert client.render_script.call_args.args[0] == ["[FIND] <toilet> (37)"]
    assert not client.render_script.call_args.kwargs["skip_execution"]
