from pathlib import Path
import subprocess,shlex,json
root=Path(__file__).parent
repo=root.parent
src=repo/'domiknows/embodiedAgent/unity'
source=(root/'bridge.sh').read_text().split("python - <<")[0].replace('bridge43_','verify43_')
for name in ['loading.py','freezer_routes.py','reservations.py']:
    source+=f"cat >domiknows/embodiedAgent/unity/{name} <<'EOF'\n"+(src/name).read_text()+"\nEOF\n"
source+="""
python -u - <<'PY'
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["1004_2","152_2","298_2","609_2","703_2","772_1","837_2"])
PY
sha256sum calibrated-reconstruction.json
cat trial-results.jsonl
"""
subprocess.run(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay && bash -s'],input=source.encode(),check=True)


