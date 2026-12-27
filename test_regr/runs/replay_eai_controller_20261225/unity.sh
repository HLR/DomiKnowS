set -eu
export R=$HOME/experiments/eai_igibson_replay
cd "$R"
mkdir vh39verify161
cd vh39verify161
cp -a ../vh39/{*.py,*.sh,*.json,*.csv,*.tsv,*.unity,observation,domiknows} .
mkdir -p batch/virtualhome
python3 - <<'PY'
from pathlib import Path
import json,csv,shutil
jobs={r['plan'] for r in csv.DictReader(open("remaining.csv"))}
assert len(jobs)==65
src=Path("../vh39/batch/virtualhome")
dst=Path("batch/virtualhome")
for path in src.iterdir():
    if path.name!="reconstructed30":(dst/path.name).symlink_to(path.resolve(),target_is_directory=True)
def omit(root,names):
    return [n for n in names if n.split('.')[0] in jobs or n.startswith("worker")]
shutil.copytree(src/"reconstructed30",dst/"reconstructed30",ignore=omit)
script=Path("worker.sh")
script.write_text(script.read_text().replace("$R/vh39","$R/vh39verify161").replace('touch "$R/virtualhome/fixture_reset.py"','test -f "$R/virtualhome/fixture_reset.py"'))
PY
seq 0 11 | xargs -P 12 -n1 bash -c 'bash worker.sh "$0" --v14' 
echo FINISHED
