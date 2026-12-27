set -eu
cd "$R/vh44"
python merge44.py
VH_STAGE_VERSION=44 python resume_workers.py
touch resumed.done
bash rebuild_profiles.sh --v18 >rebuild.log 2>&1
touch rebuild.done
cp scripts13.json results.jsonl original-benchmark.json calibrated-reconstruction.json replay/
for mode in standalone joint;do
 (bash replay.sh "$mode" > replay/"$mode".log 2>&1 && bash run-audit.sh "$mode" > replay/audit-"$mode".log 2>&1 && touch "$mode".done) &
done
wait
test -e standalone.done
test -e joint.done
python -m domiknows.embodiedAgent.unity.compare_profiles replay --explicit >compare.log
touch compare.done
