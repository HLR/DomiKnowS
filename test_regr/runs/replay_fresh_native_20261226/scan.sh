set -eu
source activate.sh
stage=$(mktemp -d "$R/scan43_XXXXXX")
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
s=s.replace('for center in centers:', '''if schedule.get("loads")==["food_egg_1004"] and n in (0,1,2):
                        from collections import Counter
                        from itertools import product
                        cnt=Counter()
                        for x,z in product(np.linspace(-.49,.49,41),repeat=2):
                            tp=end.copy()
                            tp[3:7]=q
                            tp[:3]+=(low+high-l-h)/2+span*[x,0,z]
                            tp[1]=end[1]+b[1]-l[1]+.004
                            p.resetBasePositionAndOrientation(body,tp[:3],q)
                            if overlaps(np.asarray(p.getAABB(body)),reserved):
                                cnt["reserved"]+=1
                                continue
                            hits=[str(fixed[o]) for o,_ in p.getOverlappingObjects(*p.getAABB(body)) or () if o in fixed and p.getClosestPoints(body,o,.0021)]
                            if not hits and not blocked_waypoint(p,body,fixed,tp):
                                if cnt['free']<2: print('FREE',x,z,tp,flush=True)
                                cnt['free']+=1
                            else:cnt[tuple(hits)]+=1
                        print('scan',n,cnt.most_common(10),flush=True)
                    for center in centers:''')
s=s.replace('for dx, lift in [', 'for dx, lift in [').replace('for depth in (1.3, 1.6,.7,.4):','for depth in (1.3,):')
src.write_text(s)
PY
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["837_2"])
PY
sha256sum calibrated-reconstruction.json
wc -l trial-results.jsonl
