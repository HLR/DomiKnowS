import json,shlex,subprocess
from pathlib import Path
here=Path(__file__).parent
before=here.parent/"replay_instrumented_vla_20261224"
manifest=json.loads((before/"manifest.json").read_text())
raw=json.loads((before/"instruments.json").read_text())
cases=[dict(episode=k,seed=v["seed"],scene_sha256=v["scene_sha256"],feeds=[r["subject"] for r in raw[k]["pours"]])
       for k,v in manifest.items() if "/take_chemistry_experiment/" in k]
assert len(cases)==100
cmd=["docker","exec","-i"]
for flag in ["VLABENCH_ROOT=/opt/dominows/VLABench/VLABench","PYTHONPATH=/opt/dominows/VLABench:/workspace",
             "OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","OMP_NUM_THREADS=1","MUJOCO_GL=egl","MUJOCO_EGL_DEVICE_ID=0"]:
    cmd.extend(["-e",flag])
cmd.extend(["vigorous_easley","/opt/dominows/venv/bin/python","-u","-"])
script=(here.parent/"test_regr/JointEmbodiedAgentInterface/transfer/safety/flask_fixture.py").read_text()+"\n"+(here/"scene.py").read_text()+f"\nmain({cases!r})\n"
subprocess.run(["ssh","-o","BatchMode=yes","gpu2",shlex.join(cmd)],input=script.encode(),check=True)



