set -eu
cd "$R/vh47route"

python - <<'PY'
from pathlib import Path
import json
s=json.load(open('scripts13.json'))
for mode,expected in [('reconstructed30',207),('contact',len(json.load(open('motion.json')))),('mail',3),('folded',3)]:
 rows=[json.load(p.open()) for p in Path("batch/virtualhome",mode).glob("*[0-9].json")]
 assert len(rows)==expected and all(a['status'] in ['completed','unsuccessful'] for a in rows),(mode,len(rows))
 if mode=='reconstructed30':assert set(s)=={a['key'] for a in rows}
PY
touch resumed.done
bash rebuild_profiles.sh --v19 >rebuild.log 2>&1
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
python report47.py >report.log 2>&1
head -6 report.log