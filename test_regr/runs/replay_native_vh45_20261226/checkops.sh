set -eu
source activate.sh
cd "$R/operations45_ksnUwP"
pwd
cp ../vh45/replay/audit.py replay/
sed 's|^cd .*|cd "$(dirname "$0")"|' ../vh45/run-audit.sh >audit.sh
for mode in standalone joint;do bash audit.sh "$mode" >"$mode.audit.log" 2>&1 &done
wait
wc -l replay/{standalone,joint}.jsonl
tar -czf operation.tgz -C replay standalone.jsonl joint.jsonl
sha256sum operation.tgz
