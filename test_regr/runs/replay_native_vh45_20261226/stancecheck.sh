set -eu
source activate.sh
dir=$(mktemp -d "$R/assay45_XXXXXX")
echo "$dir"
cd "$dir"
for mode in left center right; do
    mkdir -p "$mode/batch/virtualhome"
    cd "$mode"
    cp -r "$R/vh45/domiknows" .
    cp "$R/alt44_geIpEJ/calibrated-reconstruction.json" .
    for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh44/$file" .;done
    for f in "$R/vh44/batch/virtualhome/"*; do
        case "$(basename "$f")" in checkpoint) continue;; esac
        ln -s "$f" batch/virtualhome/
    done
    ln -s "$R/stance45_7kP2Lr/$mode/batch/virtualhome/isolated30" batch/virtualhome/checkpoint
    cd ..
done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cat >check.py <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["26_1"])
PY
for mode in left center right;do
(
cd "$mode"
cp ../check.py .
for i in {1..36};do if test -s batch/virtualhome/checkpoint/26_1-op9.json;then break;fi;sleep 4;done
python -u check.py >test.log 2>test.err && echo "$mode verified" || echo "$mode failed"
) &
done
wait
for mode in left center right; do echo "$mode";cat "$mode/test.err";cat "$mode/trial-results.jsonl";done

