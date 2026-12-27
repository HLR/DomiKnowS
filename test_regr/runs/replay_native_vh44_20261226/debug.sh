set -eu
source activate.sh
stage=$(mktemp -d "$R/cup44_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../alt44_geIpEJ/domiknows .
cp ../alt44_geIpEJ/calibrated-reconstruction.json .
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh44/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh44/batch/virtualhome/"*; do
    case "$(basename "$f")" in checkpoint) continue;; esac
    ln -s "$f" batch/virtualhome/
done
ln -s "$R/navigation44_xOodwB/batch/virtualhome/isolated30" batch/virtualhome/checkpoint
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cat batch/virtualhome/checkpoint/26_1-op9.repair.json
cat batch/virtualhome/checkpoint/26_1-op9.ftaa_script.txt
python -u - <<'PY'
from pathlib import Path
p=Path("domiknows/embodiedAgent/unity/loading.py")
s=p.read_text()
needle='    axes = [0, 2]'
s=s.replace(needle,'''    print("INIT",init,end,floors,flush=True)
    for o in fixed:
        aa,bb=map(np.asarray,p.getAABB(o))
        if np.all(bb>[-2.2,.7,-3.1]) and np.all(aa<[-.6,1.6,-1.5]):
            print("BOX",fixed[o],aa.round(3),bb.round(3),flush=True)
'''+needle)
s=s.replace('            final = route[-1]', '            print("CLEAR",mode,route[-1],flush=True)\n            final = route[-1]')
s=s.replace('                result.setdefault("blocker", trial["blocker"])','                print("BLOCK",mode,trial["blocker"],trial["blocked_sample"],flush=True)\n                result.setdefault("blocker", trial["blocker"])')
p.write_text(s)

from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["26_1"])
PY
sha256sum calibrated-reconstruction.json
cat trial-results.jsonl

