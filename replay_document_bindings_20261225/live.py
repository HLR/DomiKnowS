"""Run the optional adapter test with VLABench assets and a disposable Python source overlay."""
import shlex
import subprocess
import tarfile
import io
from pathlib import Path
src=Path("test_regr/VLABenchAgentInterface")
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode="w:gz") as archive:
    for folder in (src,Path("domiknows"),Path("test_regr/EmbodiedAgentInterface")):
        import os
        for directory, children, files in os.walk(folder):
            children[:] = [n for n in children if n not in ("data","__pycache__",".venv")]
            for name in files:
                if name.endswith(".py") or name == "planning_benchmark.json":
                    path = Path(directory)/name
                    archive.add(path,arcname=path.as_posix(),recursive=False)
    if Path("test_regr/__init__.py").exists():
        archive.add("test_regr/__init__.py")
    for path in Path("test_regr").glob("embodied*.py"):
        archive.add(path)
runner="""
import sys, tempfile, subprocess, tarfile, os
with tempfile.TemporaryDirectory() as work:
    with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as arc:
        arc.extractall(work,filter='data')
    with open(work+'/test_regr/__init__.py','a') as f:
        print('',"__path__.append('/workspace/test_regr')",sep=chr(10),file=f)
    os.environ['PYTHONPATH']=work+':'+os.environ['PYTHONPATH']
    subprocess.run([sys.executable,'-m','pytest','-q','-rs','--tb=short',
        'test_regr/VLABenchAgentInterface/test/test_articulated_goals.py::test_live_joint_adapter_against_optional_simulator'],cwd=work,check=True)
"""
args=['docker','exec','-i']
for item in ['VLABENCH_ROOT=/opt/dominows/VLABench/VLABench','PYTHONPATH=/opt/dominows/VLABench:/workspace',
             'MUJOCO_GL=egl','MUJOCO_EGL_DEVICE_ID=0','VLABENCH_ARTICULATION_SIM_TESTS=1','OMP_NUM_THREADS=1']:
    args.extend(['-e',item])
args.extend(['vigorous_easley','/opt/dominows/venv/bin/python','-c',runner])
subprocess.run(['ssh','-o','BatchMode=yes','gpu2',shlex.join(args)],input=buf.getvalue(),check=True)
