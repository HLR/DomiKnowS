"""Small independent Bullet scenes for validating the controller probes."""
from pathlib import Path
from tempfile import TemporaryDirectory


def run(p, module):
    p.connect(p.DIRECT)
    try:
        box = p.createCollisionShape(p.GEOM_BOX, halfExtents=[.025]*3)
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "drawer.urdf"
            model.write_text("""<robot name="fixture">
              <link name="base"/>
              <link name="drawer">
                <collision><geometry><box size=".05 .05 .05"/></geometry></collision>
              </link>
              <joint name="slide" type="prismatic">
                <parent link="base"/><child link="drawer"/><axis xyz="1 0 0"/>
                <limit lower="0" upper=".3" effort="30" velocity=".7"/>
              </joint></robot>""")
            fixture = p.loadURDF(str(model), useFixedBase=True)
        request = dict(engine="igibson", rule="necessary_sweep_clear", operation=0,
                       prefix_sha256="b"*64, state_sha256="c"*64, action="open",
                       subject="drawer", destination=None)
        for blocked in (False, True):
            if blocked:
                p.createMultiBody(0, box, basePosition=[.15,0,0])
            data = module.motor_preflight(request, p, fixture, 0, .25,
                                          relative_speed_bound=2., required_m=.001)
            assert module.certify(request, data["controller"]) is (not blocked)
            assert p.getJointState(fixture, 0)[0] == 0
            print("sweep", blocked, data["controller"]["ticks"])
        p.setGravity(0,0,-9.81)
        table = p.createMultiBody(0, p.createCollisionShape(p.GEOM_BOX, halfExtents=[.3,.3,.05]),
                                  basePosition=[2.,0,-.05])
        cup = p.createMultiBody(1, box, basePosition=[2.,0,.06])
        request.update(rule="transfer_compatible", action="right_place_ontop",
                       subject="cup", destination="table")
        for blocked in (False, True):
            if blocked:
                p.createMultiBody(0, box, basePosition=[2.04,0,.06])
            constraint = p.createConstraint(cup, -1, -1, -1, p.JOINT_FIXED,
                                            [0,0,0], [0,0,0], [2,0,.06])
            def release(i):
                if i == 1:
                    p.removeConstraint(constraint)
            data = module.placement_preflight(
                request, p, cup, table, command=release, held=lambda: p.getNumConstraints() == 1,
                relation=lambda: bool(p.getContactPoints(cup, table)), ticks=120,
                relative_speed_bound=2., required_m=.001, geometry={})
            assert module.certify(request, data["controller"]) is (not blocked)
            assert p.getBasePositionAndOrientation(cup)[0][2] == .06
            print("placement", blocked, data["controller"]["ticks"])
    finally:
        p.disconnect()
