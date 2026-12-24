"""Run physical positive and negative controls with Bullet on an isolated CPU."""
from pybullet_utils.bullet_client import BulletClient
import pybullet
import numpy as np
from geometry import solid, placement_search, classify, travel


def run():
    p = BulletClient(connection_mode=pybullet.DIRECT)
    try:
        box = lambda dims: solid(p, ["box","(0,0,0)",dims],np.ones(3))[0]
        floor = p.createMultiBody(baseCollisionShapeIndex=box("(1,.1,1)"),basePosition=(0,-.05,0))
        payload = box("(.06,.06,.06)")
        options = dict(mass=.1,friction=.4,mode="inside",occupants=[],material_compatible=True,
                       aperture=[.1,.1])
        def trial(**kwargs):
            return placement_search(p,payload,floor,([-.3,0,-.3],[.3,.3,.3]),**dict(options,**kwargs))
        assert trial()
        assert trial(material_compatible=None) is None
        assert trial(aperture=[.04,.05]) is None
        obstruction = p.createMultiBody(baseCollisionShapeIndex=box("(.1,.2,.1)"),basePosition=(0,.1,0))
        result = trial(occupants=[obstruction])
        assert result and abs(result[0])>.1
        wall = p.createMultiBody(baseCollisionShapeIndex=box("(1,.3,1)"),basePosition=(0,.15,0))
        assert trial(occupants=[wall,obstruction]) is None
        assert classify([.01,.01],[.05],0.)=="uncertain"
        assert classify([.04,.04],[.05],0.)=="bounded"
        assert classify([.04,-.001],[.05],0.)=="overlap"
        print("8 Bullet placement and interval controls passed")
    finally:
        p.disconnect()


if __name__=="__main__":
    run()