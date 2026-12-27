set -eu
source activate.sh
stage=$(mktemp -d "$R/operations45_XXXXXX")
echo "$stage"
cd "$stage"
mkdir replay
cp ../validated45_R6Gfgd/calibrated-reconstruction.json replay/
cp ../vh45/replay/{original-benchmark.json,results.jsonl,scripts13.json} replay/
cp -r ../vh45/dfa .
cp ../vh45/domiknows/embodiedAgent/unity/{basin_reach.py,fixture_trials.py} dfa/domiknows/embodiedAgent/unity/
sed 's|^cd .*|cd "$(dirname "$0")"|' ../vh45/replay.sh >replay.sh
for mode in standalone joint;do bash replay.sh "$mode" >"$mode".log 2>&1 &done
wait
cp ../vh45/replay/audit.py replay/
sed 's|^cd .*|cd "$(dirname "$0")"|' ../vh45/run-audit.sh >audit.sh
for mode in standalone joint;do bash audit.sh "$mode" >"$mode.audit.log" 2>&1 &done
wait
wc -l replay/{standalone,joint}.jsonl
tar -czf operation.tgz -C replay standalone.jsonl joint.jsonl
sha256sum operation.tgz
