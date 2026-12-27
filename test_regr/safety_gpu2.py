"""Run selected VLABench tests on gpu2 against the current local source."""
import io
import os
import shlex
import subprocess
import tarfile
import xml.etree.ElementTree as ET

from test_regr.run_safety_regressions import ROOT, SAFETY


REMOTE = """
import os, sys, tarfile, tempfile, subprocess
from pathlib import Path
base = Path.home() / 'DomiKnowS/test_regr/runs'
base.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=base, prefix='.safety-gpu2-') as tmp:
    os.chdir(tmp)
    with tarfile.open(fileobj=sys.stdin.buffer, mode='r|gz') as archive:
        archive.extractall(filter='data')
    os.environ.update(DOMIKNOWS_SAFETY_GPU2='0', DOMIKNOWS_LOG_DIR=tmp+'/logs',
                      CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl', PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '--tb=short',
                             '-p', 'no:cacheprovider', '--junitxml=results.xml', *sys.argv[1:]])
    if result.returncode not in (0, 1):
        sys.exit(result.returncode)
    print('GPU2_XML', Path('results.xml').read_text())
"""


def run_remote(items):
    targets = [f"{item.path.relative_to(ROOT).as_posix()}::{item.name}" for item in items]
    # Include the working copies of tracked modules, without replay data or local environments.
    paths = subprocess.check_output([
        "git", "ls-files", "-z", "domiknows/*.py", "test_regr/pytest.ini",
        "test_regr/JointEmbodiedAgentInterface/*.py", "test_regr/VLABenchAgentInterface/*.py",
        "test_regr/EmbodiedAgentInterface/*.py", "test_regr/VLABenchAgentInterface/planning_benchmark.json",
        "test_regr/EmbodiedAgentInterface/scenes/*.json",
        "test_regr/JointEmbodiedAgentInterface/transfer/safety/*.json",
    ], cwd=ROOT).decode().split("\0")
    files = {ROOT / path for path in paths if path}
    for module in ("__init__", "conftest", "embodied_runtime", "embodied_rule_revision",
                   "common_backbone", "run_safety_regressions"):
        files.add(ROOT / "test_regr" / (module + ".py"))
    selected = {i.path for i in items}
    files.update(selected)
    files.add(SAFETY / "conftest.py")
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz", compresslevel=1) as archive:
        for path in sorted(files):
            if path.name.startswith("test_") and path not in selected:
                continue
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    container = os.getenv("DOMIKNOWS_GPU2_CONTAINER", "embodied_native_1227")
    command = shlex.join(["docker", "exec", "-i", container, "python", "-c", REMOTE, *targets])
    result = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "gpu2", command],
                            input=data.getvalue(), capture_output=True, timeout=300)
    output = result.stdout.decode(errors="replace")
    if result.returncode or "GPU2_XML" not in output:
        raise RuntimeError(output + result.stderr.decode(errors="replace"))
    cases = ET.fromstring(output.split("GPU2_XML", 1)[1].strip()).findall(".//testcase")
    results = {}
    for item in items:
        case, = [c for c in cases if c.get("name") == item.name
                 and c.get("classname").split(".")[-1] == item.path.stem]
        issue = next((child for child in case if child.tag in ("failure", "skipped", "error")), None)
        results[item.nodeid] = None if issue is None else f"gpu2 {issue.tag}: {issue.get('message')}\n{issue.text}"
    return results
