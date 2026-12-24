from contextlib import contextmanager
from copy import deepcopy
import pytest
from domiknows.embodiedAgent.unity.archive import attach, verify_archive
from domiknows.embodiedAgent.unity.extensions import resume
from domiknows.embodiedAgent.unity.proxies import recover_supports
from domiknows.embodiedAgent.unity.session import digest

SCRIPT = ["[POUR] <water> (1.3) <sink> (1.4)", "[FIND] <sink> (1.4)"]


class Clone:
    disposable = True

    def __init__(self):
        self.controllers = {"POUR": self, "FIND": self}
        self.state = dict(installation="legacy", scene="reset", graph={"id":1}, poses={"3":[1]},
                          joints={}, held=[3], contacts=[], fluids_ml={"3":10,"4":0},
                          circuits={}, cursor=0, prefix=digest([]))
        self.drained = 2
        self.spill_free = True

    @contextmanager
    def clone_at(self, index):
        yield deepcopy(self)

    def checkpoint(self):
        return self.state

    def resolve(self, i):
        return i if i in (3,4) else None

    def ready(self, clone, targets):
        return True

    def command(self, clone, targets, tick):
        if targets == (3,4):
            clone.state["fluids_ml"] = {"3":5,"4":3}

    def physics_step(self):
        return dict(tick=1, teleported=False, contacts_reviewed=True,
                    drained_ml=self.drained, spill_free=self.spill_free)

    def finished(self, clone, targets):
        return True

    def verify(self, before, after, targets):
        return before["held"] == after["held"]

    def commit(self,index,prefix):
        self.state.update(cursor=index+1,prefix=prefix)
        return True


def test_pour_then_native_preserves_state():
    c = Clone()
    result = resume(c,SCRIPT,0,c.state)
    assert result["diagnostic_only"]
    assert result["checkpoint"]["prefix"] == digest(SCRIPT)
    assert result["checkpoint"]["fluids_ml"] == {"3":5,"4":3}
    assert c.state["cursor"] == 0 and c.state["fluids_ml"]["3"] == 10


@pytest.mark.parametrize("bad",["lost","spill","absent","stale","missing"])
def test_handoff_cannot_skip_or_fabricate_transition(bad):
    c = Clone()
    if bad == "stale":
        with pytest.raises(ValueError):
            resume(c,SCRIPT,0,dict(c.state,held=[]))
        return
    if bad == "lost":
        c.drained = 0
    if bad == "spill":
        c.spill_free = False
    if bad == "absent":
        c.controllers.pop("FIND")
    if bad == "missing":
        c.controllers.pop("POUR")
    assert resume(c,SCRIPT,0,c.state) is None
    assert c.state["cursor"] == 0


def test_diagnostic_support_preserves_ids_and_original_scene():
    g = dict(nodes=[dict(id=i,class_name=n) for i,n in [(1,"bathroom"),(41,"counter"),(1001,"hands_both")]],
             edges=[dict(from_id=i,to_id=1,relation_type="INSIDE") for i in [41,1001]])
    scene,script,changes,edits = recover_supports(g,"[FIND] <hands_both> (1.1001)",{},{"washingsponge"})
    assert len(g["edges"]) == 2 and len(scene["edges"]) == 3
    assert changes[1001]["original"]=="hands_both" and edits==[["add",1001,41]]
    assert script=="[FIND] <washingsponge> (1.1001)"


def test_archive_cannot_change_player(tmp_path):
    with pytest.raises(ValueError):
        verify_archive(tmp_path,[])
    installation = dict.fromkeys(["level0","resources.assets","globalgamemanagers","sharedassets0.assets"],"a")
    m = dict(installation=installation,diagnostic_only=True)
    env = dict(manifest=m,sha256=digest(m))
    with pytest.raises(ValueError):
        attach(env,dict(hashes=dict(installation,level0="b"),diagnostic_only=True))

def test_approach_is_bound_to_instance_and_verb():
    from domiknows.embodiedAgent.unity.extensions import appliance_targets
    assert appliance_targets(["[WALK] <dishwasher> (1.1001)", "[FIND] <dishwasher> (1002)",
                              "[FIND] <washing_machine> (1001)", "[PUTBACK] <plate> (12) <dishwasher> (10)"]) == [1001,1002,-1,-1]


def test_shorter_trace_cannot_replace_the_requested_operation(tmp_path):
    import json
    from domiknows.embodiedAgent.unity.coverage_audit import candidates
    directory=tmp_path/"appliance24"
    directory.mkdir()
    (directory/"a-op4.tsv.gz").touch()
    record=dict(prefix_only=True,submitted=4,diagnostic_only=True,key="a")
    meta=directory/"a-op4.json"
    meta.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        list(candidates(tmp_path,"a",4,"[OPEN] <dishwasher> (4)"))
    meta.write_text(json.dumps(dict(record,submitted=5)))
    assert len(list(candidates(tmp_path,"a",4,"[OPEN] <dishwasher> (4)")))==1


def test_controller_checkpoint_refuses_unrelated_targets():
    c=Clone()
    assert resume(c,["[POUR] <water> (1.3) <sink> (1.999)"],0,c.state) is None
    with pytest.raises(ValueError):
        resume(c,["[POUR] <water> (1.3) <sink> (1.3)"],0,c.state)


def test_original_player_cannot_resume_from_graph_only():
    from domiknows.embodiedAgent.unity.extensions import continue_prefix
    prefix = dict(length=0,status="completed")
    assert continue_prefix(object(), SCRIPT, prefix)["status"]=="checkpoint_unavailable"
    c = Clone()
    c.synchronized_runtime = lambda previous:c
    c.export_checkpoint = c.checkpoint
    assert continue_prefix(c, SCRIPT, prefix)["status"]=="continued"
    assert continue_prefix(c, SCRIPT, dict(prefix,status="unsuccessful"))["status"]=="prefix_unavailable"
