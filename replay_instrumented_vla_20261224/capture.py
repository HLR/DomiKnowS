"""Run from the repository root. Direct native stdout to a fresh capture directory."""
from pathlib import Path
import subprocess,sys,shlex

here=Path(__file__).parent
def capture(name,source):
    command=["docker","exec","-i"]
    for binding in ["OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1","OMP_NUM_THREADS=1",
                    "MUJOCO_GL=egl","MUJOCO_EGL_DEVICE_ID=0",
                    "PYTHONPATH=/opt/dominows/VLABench:/workspace",
                    "VLABENCH_ROOT=/opt/dominows/VLABench/VLABench"]:
        command.extend(["-e",binding])
    command.extend([sys.argv[2],"/opt/dominows/venv/bin/python","-u","-"])
    with (here/(name+".log")).open("xb") as out,(here/(name+".err")).open("xb") as err:
        subprocess.run(["ssh","-o","BatchMode=yes",sys.argv[1],shlex.join(command)],
                       input=source.encode(),stdout=out,stderr=err,check=True)
if __name__=="__main__":
    if len(sys.argv)!=3:raise SystemExit("capture.py HOST CONTAINER")
    fixture=Path("test_regr/JointEmbodiedAgentInterface/transfer/safety/flask_fixture.py")
    capture("batch",fixture.read_text()+"\n"+(here/"generate.py").read_text())
    prefix="import json;cases=json.loads("+repr((here/"cases.json").read_text())+")\n"
    for name in ("repair","toys"):
        capture(name,prefix+(here/(name+".py")).read_text())

