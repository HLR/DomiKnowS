set -eu
source activate.sh
stage=$(mktemp -d "$R/slots_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../vh42/domiknows .
cp ../vh42/investigate70/test5/calibrated-reconstruction.json calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration batch results.jsonl;do ln -s "$R/vh42/$file" .;done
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
src.write_text(s)
PY
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["772_1","837_2","487_1"])
PY
sha256sum calibrated-reconstruction.json
wc -l trial-results.jsonl
