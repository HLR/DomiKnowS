"""Bind decisions in the final archive to each new measurement."""
from copy import deepcopy
from pathlib import Path
import gzip,json
from hashlib import sha256
import pytest
from domiknows.embodiedAgent.unity.session import digest
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
from domiknows.embodiedAgent.unity.calibrated_fixtures import valid,evaluate

d=Path(__file__).parent
before=d.parent/"replay_native_vh45_20261226"
data=json.load(open(d/"final/calibrated-reconstruction.json"))
scenes=data["profile"]["scenes"]

def test_verified_profile():
    Reconstruction(data)
    original=json.load(open(d/"vh46cal/calibrated-reconstruction.json"))["profile"]["scenes"]
    assert {k for k in scenes if original[k]!=scenes[k]}=={"772_1","26_1","429_2"}
    assert (d/"vh46cal/scripts13.json").read_bytes()==(before/"raw/scripts13.json").read_bytes()

@pytest.mark.parametrize("plan,i,folder",[
    ("397_1",6,"face"),("594_2",4,"meter"),("327_2",6,"counterturn"),("826_1",9,"outward"),
    ("772_1",17,"prior_reach"),("26_1",9,"prior_cup"),("429_2",8,"prior_basin")])
def test_captured_operation(plan,i,folder):
    s=scenes[plan]
    r=s["calibrated_trials"][str(i)]
    root={"prior_reach":before.parent/"replay_native_vh44_20261226/release",
          "prior_cup":before/"release","prior_basin":before/"validated"}.get(folder,d/"receipts"/folder)
    p=root/f"{plan}-op{i}"
    assert valid(r,s) and evaluate(r)=={"compatible_pair":True}
    assert sha256(p.with_suffix(".tsv.gz").read_bytes()).hexdigest()==r["trace"]
    assert sha256(p.with_suffix(".audit").read_bytes()).hexdigest()==r["audit"]
    assert digest(json.load(gzip.open(p.with_suffix(".graph.gz"))))==r["reset"]==s["geometry"]
    if not folder.startswith("prior"):
        assert digest(json.load(open(d/"receipts/inputs"/(plan+".json"))))==s["graph"]
    bad=deepcopy(r)
    if r["source"]=="meter":
        bad["measurement"]["record"]=bad["measurement"]["record"].replace("parcel-hit","lost",1)
        bad["audit"]=sha256(bad["measurement"]["record"].encode()).hexdigest()
    else:
        assert r["measurement"]["settled"]==9
        bad["measurement"]["settled"]=8
    assert not evaluate(bad)
