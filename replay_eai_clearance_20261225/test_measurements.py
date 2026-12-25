"""Exercise each new positive observation and its counterexample."""
import json
from pathlib import Path
import pytest
from domiknows.embodiedAgent.unity.calibrated_fixtures import evaluate

root=Path(__file__).parent
rows={(r['plan'],r['index']):r for r in map(json.loads,(root/'trial-results.jsonl').read_text().splitlines())}

@pytest.mark.parametrize('plan,index,field',[
    ('327_2',10,'endpoint'),('650_2',12,'avatar_clear'),('755_2',9,'held'),
    ('532_1',11,'retained'),('710_2',7,'accessible'),('788_1',9,'accessible'),('788_1',12,'retained')])
def test_gained_check_needs_measured_evidence(plan,index,field):
    record=rows[plan,index]
    assert record["passed"] and evaluate(record)
    assert record["measurement"][field] is True
    broken=dict(record,measurement=dict(record["measurement"],**{field:False}))
    assert not evaluate(broken)

def test_incomplete_cabinet_close_cannot_be_approved_by_flag():
    record=rows["532_1",6]
    assert record["measurement"]["endpoint"] is False
    assert not evaluate(dict(record,passed=True))
