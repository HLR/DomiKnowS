"""Exercise the actual calibrated evidence, including missing and contradictory observations."""
import csv,json
from pathlib import Path
import pytest
from domiknows.embodiedAgent.unity.calibrated_fixtures import evaluate
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction

root=Path(__file__).parent
data=json.loads((root/"rotated/calibrated-reconstruction.json").read_text())
changes=list(csv.DictReader((root/"operation-changes.csv").open()))
gains=[r for r in changes if r['expanded']=='True']

def test_bound_archive():
    Reconstruction(data)
    assert len(gains)==8

@pytest.mark.parametrize("item",gains,ids=[x["plan"]+"-"+x["index"] for x in gains])
def test_check_requires_its_measurement(item):
    scene=data["profile"]["scenes"][item["plan"]]
    row=scene["calibrated_trials"][item["index"]]
    assert row["rule"]==item["rule"] and row["command"]==item["command"]
    assert evaluate(row)
    field={"open":"endpoint","close":"endpoint","pour":"held","putback":"retained","putin":"retained"}[row["action"]]
    assert row["measurement"][field] is True
    broken=dict(row,measurement=dict(row["measurement"],**{field:False}))
    assert not evaluate(broken)


@pytest.mark.parametrize('plan,index',[('850_1',7),('850_1',10),('850_1',12),('954_2',20)])
def test_garment_clearance_stays_unknown(plan,index):
    row=next(r for r in map(json.loads,(root/'trial-results.jsonl').open()) if r['plan']==plan and r['index']==index)
    assert row["passed"] is False
    assert not evaluate(dict(row, passed=True))
    assert str(index) not in data["profile"]["scenes"][plan]["calibrated_trials"]
