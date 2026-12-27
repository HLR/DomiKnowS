from pathlib import Path
import json,base64,collections,hashlib
here=Path(__file__).parent
controls=collections.Counter()
images=set()
seeds=set()
data=json.loads((here/"instruments.json").read_text())
assert len(data)==len(set(r['scene_sha256'] for r in data.values()))==600
keys={(k.split('/')[1],int(k.split('example')[-1])):k for k in data}
manifest={}
for line in (here/"batch.log").open():
    if not line.startswith("ROW "):continue
    row=json.loads(line[4:])
    key=keys[row['task'],row['i']%100]
    directory=here/"replacements"/key
    img=(directory/'input/input.png').read_bytes()
    assert img==base64.b64decode(row["image"])
    fingerprint=hashlib.sha256(img).hexdigest()
    assert key not in manifest and row['seed'] not in seeds and fingerprint not in images
    seeds.add(row["seed"])
    images.add(fingerprint)
    manifest[key]=dict(seed=row["seed"],scene_sha256=data[key]["scene_sha256"],image_sha256=fingerprint)
    sc=row["scene"]
    names=[c["name"] for c in sc["components"]]
    plan=json.loads((directory/"output/operation_sequence.json").read_text())["skill_sequence"]
    args=[names[next(iter(op["params"].values()))] for op in plan]
    if "values" in row:
        word,=[w for w in ("smallest","medium","largest") if w in sc["instructions"][0]]
        rank=("smallest","medium","largest").index(word)
        assert args==[sorted(row["values"],key=row["values"].get)[rank]]
        controls[word]+=1
    else:
        assert args[::3]==[t["src"] for t in row["traces"]]
        for j,(trace,p) in enumerate(zip(row["traces"],data[key]["pours"],strict=True)):
            assert p["operation"]==3*j+1 and p["destination"]==args[3*j+1]==trace["dest"]
            assert p["subject"]==args[3*j]==trace["src"]
            assert p["fill_before_ml"][0]<=20+35*j<=p["fill_before_ml"][1]
            assert p["dose_ml"][0]<=35<=p["dose_ml"][1]
            assert trace["clearance"]>0 and trace["base"][2]>trace["mouth"][2]
            assert "material_compatible" not in p
assert len(manifest)==600 and sum(controls.values())==100
(here/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,indent=2))
print(len(manifest),"unique resets and images",controls)

