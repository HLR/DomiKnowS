set -eu
source activate.sh
cd "$R/assay45_oLIo1Z"
for mode in left right center;do (
cd "$mode"
for i in {1..100}; do if test -s batch/virtualhome/checkpoint/26_1-op9.json;then break;fi;sleep 6;done
test -s batch/virtualhome/checkpoint/26_1-op9.json || exit 1
python -u check.py >test2.log 2>test2.err
) & done
wait
for mode in left right center;do echo "$mode";grep 'basin-approach' "$mode"/batch/virtualhome/checkpoint/26_1-op9.audit||true;cat "$mode"/trial-results.jsonl;done
