"""Native replay checks for the two final freezer placements."""
import json
from pathlib import Path
import numpy as np
import pytest
from domiknows.embodiedAgent.unity.freezer_routes import raised_routes
from domiknows.embodiedAgent.unity.reconstruction import Reconstruction
from domiknows.embodiedAgent.unity.calibrated_fixtures import evaluate

root=Path(__file__).parent
before=root.parent/'replay_native_vh43_20261225/rotated/calibrated-reconstruction.json'
current=json.loads((root/'calibrated-reconstruction.json').read_text())
trials=current['profile']['scenes']['837_2']['calibrated_trials']

def test_unchanged_sources_and_existing_proofs():
    Reconstruction(current)
    baseline=json.loads(before.read_text())['profile']
    scene=current['profile']['scenes']['837_2']
    prior=baseline['scenes']['837_2']['calibrated_trials']
    assert set(trials)-set(prior)=={'16','19'}
    assert all(trials[k]==v for k,v in prior.items())
    prior.update(trials)
    assert baseline==current['profile']

@pytest.mark.parametrize('i,occupants',[('16',['1001','1002']),('19',['1001','1002','1003'])])
def test_release(i,occupants):
    row=trials[i]
    m=row['measurement']
    assert evaluate(row)
    assert m['occupants']==occupants and m['settled']==9 and m['samples']>3000
    assert m['waypoints'][-2][1]>m['waypoints'][-1][1]
    for field in ('retained','clear','inside'):
        assert not evaluate(dict(row,measurement=dict(m,**{field:False})))

def test_off_center_pivot_and_low_ceiling():
    lo=np.zeros(3)
    hi=np.array([.8,.5,.6])
    start=np.array([.1,.2,-.4,0.,0.,0.,1.])
    end=np.array([.3,.04,.22,0.,0.,0.,1.])
    lower=np.array([.1,.0,.14])
    upper=np.array([.4,.08,.28])
    poses=[x.copy() for x in (start,end,lower,upper)]
    routes=list(raised_routes(start,end,end,lo,hi,lower,upper))
    assert routes
    for route in routes:
        assert len(route)==6
        center=route[3][:3]-end[:3]+(lower+upper)/2
        assert np.all(center-(upper-lower)/2>=lo)
        assert np.all(center+(upper-lower)/2<=hi)
        assert np.array_equal(route[-2][[0,2]],end[[0,2]])
    for pose,copy in zip((start,end,lower,upper),poses):
        assert np.array_equal(pose,copy)
    hi[1]=.1
    assert not list(raised_routes(start,end,end,lo,hi,lower,upper))
