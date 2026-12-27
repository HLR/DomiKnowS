set -eu
dir=$(mktemp -d "$PWD/retry44_XXXXXX")
echo "$dir"
cat > "$dir/check.sh" <<'SCRIPT'
set -eu
mode=$1
while ! test -s "$HOME/experiments/eai_igibson_replay/pose44_c4W6Fr/$mode/batch/virtualhome/isolated30/772_1-op17.json";do sleep 4; done
source activate.sh
stage=$(mktemp -d "$R/alt44_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../vh44/domiknows .
cp ../vh44/calibrated-reconstruction.json .
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration results.jsonl;do ln -s "$R/vh44/$file" .;done
mkdir -p batch/virtualhome
for f in "$R/vh44/batch/virtualhome/"*; do
    case "$(basename "$f")" in wrist|reach) continue;; esac
    ln -s "$f" batch/virtualhome/
done
ln -s "$R/pose44_c4W6Fr/$mode/batch/virtualhome/isolated30" batch/virtualhome/reach
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -u - <<'PY'
from pathlib import Path
import json,re
def edit(name,old,new):
    p=Path("domiknows/embodiedAgent/unity/"+name+".py")
    s=p.read_text()
    s,n=re.subn(old,new,s)
    assert n==1,(name,n)
    p.write_text(s)
edit("fixture_trials",r'source\s*==\s*"reconstructed30"\s*and identities\(row\)\[1\]\s*==\s*"dishwasher"', 'source in ("isolated30","reconstructed30") and identities(row)[1] in ("cupboard","freezer","dishwasher")')
edit("calibrated_fixtures",r'action != "putback"\s+or row\["rule"\] != TRANSFER\s+or identities\(row\)\[1\] != "dishwasher"', '(action,identities(row)[1]) not in (("putback","cupboard"),("putin","freezer"),("putback","dishwasher")) or row["rule"] != TRANSFER')
edit("grasp_trials",r'if proposed\["measurement"\]', 'print("TRIAL",row["plan"],str(proposed["measurement"])[-500:],flush=True)\n        if proposed["measurement"]')
from domiknows.embodiedAgent.unity.fixture_evidence import audit
from domiknows.embodiedAgent.unity.fixture_trials import build
from domiknows.embodiedAgent.unity.session import digest
p=Path("calibrated-reconstruction.json")
data=json.loads(p.read_text())
scenes=data['profile']['scenes']
refs=[]
for k,i in [('341_1','4'),('772_1','17')]:
    op=scenes[k]["probe"]["operations"][i]
    refs.append(dict(plan=k,index=i,pending='True',command=op['command'],rule=op['rule']))
probes=audit(Path("batch/virtualhome"),refs,json.loads(Path("scripts13.json").read_text()))
for plan,probe in probes.items():
    orig=scenes[plan]["probe"]
    assert orig["graph"]==probe["graph"]
    for i,op in probe["operations"].items():
        sources=orig["operations"][i]["sources"]
        new=[x for x in op["sources"] if x["source"]=="reach" and x["reset"]==scenes[plan]["geometry"]]
        print(plan,i,len(new),flush=True)
        assert not any(x["source"]=="reach" for x in sources)
        sources.extend(new)
data["sha256"]=digest(data["profile"])
p.write_text(json.dumps(data))
build(".",list(probes))
PY
sha256sum calibrated-reconstruction.json
cat trial-results.jsonl
SCRIPT
export dir
printf '%s\n' 40 65 -65 20 -20 | xargs -P 3 -I% bash -c 'timeout 600 bash "$dir/check.sh" "$1" > "$dir/$1.log" 2>"$dir/$1.err";echo "$1" "$?"' _ %
for f in "$dir"/*.log;do echo "$f";cat "$f";done
