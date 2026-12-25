set -eu
source activate.sh
stage=$(mktemp -d "$R/diag43_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../vh43/domiknows .
cp ../rot43_1A48q3/calibrated-reconstruction.json calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration batch results.jsonl;do ln -s "$R/vh43/$file" .;done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
src=Path("domiknows/embodiedAgent/unity/loading.py")
s=src.read_text()
needle="                    for center in centers:"
assert s.count(needle)==1
s=s.replace(needle,'''                    if reserved or required:
                        for x in (-.48,.48,-.3,.3,-.15,.15,0):
                            for z in (-.48,.48,-.28,.28,0):
                                centers.append((low + high - l - h) / 2 + span * [x,0,z])
'''+needle)
needle="                for x, z in offsets:"
assert s.count(needle)==1
s=s.replace(needle,'''                if reserved or required:
                    offsets.extend((x,z) for x in (-.48,.48,-.37,.37,-.24,.24,0) for z in (-.48,.48,-.37,.37,-.24,.24,0))
'''+needle)
s=s.replace('if receiver == "freezer" and n == 0:', 'if receiver == "freezer":')
s=s.replace('for center in centers:\n                        target = end.copy()', 'for center in centers:\n                        target = end.copy()\n                        target[3:7] = q')
s=s.replace('Rotation.from_euler("y", 90, degrees=True).as_quat(),','Rotation.from_euler("y", 90, degrees=True).as_quat(),\n                    *[Rotation.from_euler("y", yaw, degrees=True).as_quat() for yaw in (45,-45,22.5,-22.5)],')
assert 'target = end.copy()\n                        target[3:7] = q' in s
s=s.replace('for dx in (0, -0.12, -0.2):','for dx, lift in [(0,.025),(0,.065),(-.08,.085),(.08,.08),(0,.11),(-.15,.095),(-.2,.025)]:').replace('at[1] += 0.025','at[1] += lift')
s=s.replace('for depth in (1.3, 1.6):','for depth in (1.3, 1.6,.7,.4):')
s=s.replace('if reserved or required:', 'if reserved or required or receiver == "freezer":')
s=s.replace('for center in centers:', '''if schedule.get("loads")==["food_egg_1004"]:
                        print("bounds",low, high,"dims",h-l,"span",span,flush=True)
                    for center in centers:''')
s=s.replace('for center in centers:', '''if schedule.get("loads")==["food_egg_1004"] and n==0:
                        print("START",init,"end",end,flush=True)
                        for o in fixed:
                            aa,bb=map(np.asarray,p.getAABB(o))
                            if np.all(bb>[-4,.7,-3.6]) and np.all(aa<[-2.8,1.7,-1.7]):
                                print("BOX",fixed[o],aa.round(3),bb.round(3),flush=True)
                        raise SystemExit
                    for center in centers:''')
src.write_text(s)
PY
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["837_2"])
PY
sha256sum calibrated-reconstruction.json
wc -l trial-results.jsonl
