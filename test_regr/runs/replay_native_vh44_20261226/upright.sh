python -u - <<'PY'
from pathlib import Path
p=Path("domiknows/embodiedAgent/unity/loading.py")
s=p.read_text()
needle='                    Rotation.from_euler("y", 90, degrees=True).as_quat(),'
assert needle in s
s=s.replace(needle,needle+"""
                    *([Rotation.from_euler("x", a, degrees=True).as_quat()
                       for a in (90,-90,85,95,-85,-95,75,105,65,115,55,125)] if receiver=="dishrack" else []),""")
s=s.replace('                for x, z in offsets:', '''                if receiver=="dishrack":
                    offsets.extend((x,z) for x in (0,-.2,.2,-.4,.4) for z in (-.35,.35,-.2,.2,-.1,.1))
                for x, z in offsets:''')
p.write_text(s)
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["961_1"])
PY
