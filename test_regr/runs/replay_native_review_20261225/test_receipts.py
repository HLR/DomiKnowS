"""Exercise the actual calibrated evidence, including missing and contradictory observations."""
import csv,json
from pathlib import Path
import pytest
from domiknows.embodiedAgent.unity.calibrated_fixtures import evaluate
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction

root=Path(__file__).parent
data=json.loads((root/"expanded.json").read_text())
gains=list(csv.DictReader((root/"operation-gains.csv").open()))

def test_bound_archive():
    Reconstruction(data)
    assert len(gains)==11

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
