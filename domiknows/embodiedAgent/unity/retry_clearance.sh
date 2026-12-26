set -eu
stage=$(basename "$PWD")
[[ "$stage" =~ ^vh[0-9]+[a-z]*$ ]] || exit 2
mkdir -p controller
cp *.cs *.py build.sh controller/
(cd controller;ln -sf ../deps deps;bash build.sh >build.log 2>&1 || { tail build.log;exit 1; })
python - "$1" <<'PY'
import json,csv,sys
scripts=json.load(open("scripts13.json"))
for mode in ['wideclock','wideturn','counterturn','clockwise','inward','outward','reach','leftstep','rightstep','wrist']:
 jobs=[]
 for row in csv.DictReader(open(sys.argv[1],encoding="utf-8-sig")):
  if row["finding"] not in ("obstructed grasp","reserved grasp access"):continue
  p,i=row["plan"],int(row["index"])
  cmd=scripts[p][i]
  assert cmd==row["command"]
  if not any(x in cmd for x in ("<dishwasher>","<freezer>","<cupboard>")):continue
  label=f"{p}-op{i}"
  from pathlib import Path
  if Path("batch/virtualhome",mode,label+".json").exists():continue
  jobs.append(dict(key=p,label=label,cmd=cmd,limit=i+1,source="vh"))
 if jobs:json.dump(jobs,open(mode+".jobs","w"))
PY
for spec in wideclock:11 wideturn:9 counterturn:8 clockwise:7 inward:5 outward:6 reach:2 leftstep:3 rightstep:4 wrist:1;do
 mode=${spec%:*}
 test -s "$mode.jobs" || continue
 (
 dest="$R/$stage$mode"
 mkdir "$dest"
 cp -a controller/*.cs controller/*.py controller/observation "$dest/"
 cp "$mode.jobs" "$dest/isolates.json"
 sed "s|/$stage\"|/$stage$mode\"|" worker.sh >"$dest/worker.sh"
 export VH_SELECTION=0 VH_WRIST=${spec#*:} VH_INTERACTIONS=0 VH_PREDECESSORS=0
 last=$(python -c "import json;print(min(6,len(json.load(open('$mode.jobs'))))-1)")
 seq 0 "$last"|xargs -P3 -I% bash "$dest/worker.sh" % --v19 --isolated >"$mode.log" 2>&1
 out="batch/virtualhome/$mode"
 if [ -L "$out" ];then
   old=$(realpath "$out")
   unlink "$out"
   mkdir "$out"
   cp -as "$old"/. "$out"/
 else mkdir -p "$out";fi
 cp -asn "$dest"/batch/virtualhome/isolated30/. "$out"/
 touch "$mode.done"
 ) &
done
wait
ls *.done