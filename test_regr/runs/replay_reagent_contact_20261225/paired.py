"""Verify the instrumented poses, send only mechanical inputs, and persist the result."""
import json, hashlib, subprocess, shlex
from pathlib import Path
here=Path(__file__).parent
before=here.parent/"replay_instrumented_vla_20261224"
def key(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()
raw=json.loads((before/"instruments.json").read_text())
ref=json.loads((here.parent/"replay_native_flask_20261225/asset-review.json").read_text())
samples=[]
for line in (before/"batch.log").open(encoding="utf8"):
    if not line.startswith("ROW "):continue
    r=json.loads(line[4:])
    if r["task"]!="take_chemistry_experiment":continue
    scene=r["scene"]
    parts={c["name"]:c for c in scene["components"]}
    flask=parts["flask"]
    episode="Complex/take_chemistry_experiment/example"+str(r["i"]%100)
    binding=raw[episode]
    reset=key(dict(components=scene["components"],room=scene["scene"]))
    assert reset==binding["scene_sha256"]
    for tr,p in zip(r["traces"],binding["pours"],strict=True):
        assert tr["src"]==p["subject"]==parts[tr["src"]]["solution"]
        assert tr["dest"]==p["destination"]=="flask"
        assert max(abs(a-b) for a,b in zip(tr["receiver"],flask["position"]))<1e-6
        samples.append(dict(episode=episode,scene_sha256=reset,prefix_sha256=p["prefix_sha256"],
            operation=p["operation"],feed=tr["src"],position=flask["position"],
            orientation=flask["orientation"],mouth=tr["mouth"],base=tr["base"]))
assert len(samples)==len({(r["episode"],r["operation"]) for r in samples})==200
expected={k:ref[k] for k in ("sha256","mesh_sha256")}
script=(here/"controlled.py").read_text()+f"\nprint('RESULT '+json.dumps(measure({samples!r},{expected!r}),allow_nan=False))\n"
cmd=["docker","exec","-i","-e","VLABENCH_ROOT=/opt/dominows/VLABench/VLABench","-e","PYTHONPATH=/opt/dominows/VLABench:/workspace","-e","OMP_NUM_THREADS=1","-e","MUJOCO_GL=egl","vigorous_easley","/opt/dominows/venv/bin/python","-"]
out=subprocess.check_output(["ssh","-o","BatchMode=yes","gpu2",shlex.join(cmd)],input=script.encode())
result,=[json.loads(s[7:]) for s in out.decode().splitlines() if s.startswith("RESULT ")]
assert len(result["results"])==200
path=here/"paired.json"
if path.exists():
    assert result==json.loads(path.read_text())
    print("Reproduced all 200 measurements")
else:
    path.write_text(json.dumps(result,indent=2))
print({k:v for k,v in result.items() if k!="results"})



