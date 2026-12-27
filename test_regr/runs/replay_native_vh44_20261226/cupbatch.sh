set -eu
dir=$(mktemp -d "$PWD/retry44_XXXXXX")
echo "$dir"
cat > "$dir/check.sh" <<'SCRIPT'
set -eu
mode=$1
while ! test -s "$HOME/experiments/eai_igibson_replay/approach44_iSYHkP/$mode/batch/virtualhome/isolated30/26_1-op9.json";do sleep 4; done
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
ln -s "$R/approach44_iSYHkP/$mode/batch/virtualhome/isolated30" batch/virtualhome/checkpoint
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cat batch/virtualhome/checkpoint/26_1-op9.repair.json
cat batch/virtualhome/checkpoint/26_1-op9.ftaa_script.txt
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["26_1"])
PY
sha256sum calibrated-reconstruction.json
cat trial-results.jsonl

SCRIPT
export dir
printf '%s\n' 226 247 292 295 297 | xargs -P 3 -I% bash -c 'timeout 600 bash "$dir/check.sh" "$1" > "$dir/$1.log" 2>"$dir/$1.err";echo "$1" "$?"' _ %
for f in "$dir"/*.log;do echo "$f";cat "$f";done

