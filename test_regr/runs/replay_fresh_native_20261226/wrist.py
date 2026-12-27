from pathlib import Path
import subprocess,json,shlex,tarfile,io
root=Path(__file__).parent
repo=root.parent
src=repo/'domiknows/embodiedAgent/unity'
ssh=['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2']
base="cd experiments/eai_igibson_replay && "
stage=subprocess.check_output([*ssh,base+'mktemp -d wristcheck_XXXXXX']).decode().strip()
print(stage,flush=True)
tar=io.BytesIO()
with tarfile.open(fileobj=tar,mode='w:gz') as f:
    for file in src.glob('*.py'):
        f.add(file,arcname='domiknows/embodiedAgent/unity/'+file.name)
    f.add(root/'calibrated-reconstruction.json',arcname='calibrated-reconstruction.json')
subprocess.run([*ssh,base+'tar xzf - -C '+stage],input=tar.getvalue(),check=True)
subprocess.run([*ssh,base+'bash -s'],input=f"""set -eu
source activate.sh
cd {stage}
cp -rn ../vh43/domiknows .
mkdir -p batch/virtualhome
for f in "$R/vh43/batch/virtualhome/"* "$R/vh44/batch/virtualhome/wrist" "$R/vh44/batch/virtualhome/reach"; do ln -s "$f" batch/virtualhome/;done
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh43/$file" .;done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u - <<'PY'
from pathlib import Path
from domiknows.embodiedAgent.unity.fixture_evidence import audit
from domiknows.embodiedAgent.unity.fixture_trials import build
import json
p=Path("calibrated-reconstruction.json")
data=json.loads(p.read_text())
scenes=data['profile']['scenes']
refs=[]
for f in Path("batch/virtualhome/wrist").glob("*.repair.json"):
    plan,i=f.name.split('.')[0].split('-op')
    op=scenes[plan]["probe"]["operations"][i]
    refs.append(dict(plan=plan,index=i,pending='True',command=op['command'],rule=op['rule']))
assert len(refs)==8
probes=audit(Path("batch/virtualhome"),refs,json.loads(Path("scripts13.json").read_text()))
for plan,probe in probes.items():
    orig=scenes[plan]["probe"]
    assert orig["graph"]==probe["graph"]
    for i,op in probe["operations"].items():
        sources=orig["operations"][i]["sources"]
        new=[x for x in op["sources"] if x["source"] in ("wrist","reach") and x["reset"]==scenes[plan]["geometry"]]
        print(plan,i,len(new),flush=True)
        sources.extend(new)
from domiknows.embodiedAgent.unity.session import digest
data["sha256"]=digest(data["profile"])
p.write_text(json.dumps(data))
build(".",list(probes))
PY
sha256sum calibrated-reconstruction.json
""".encode(),check=True)


