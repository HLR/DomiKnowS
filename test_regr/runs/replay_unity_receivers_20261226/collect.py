"""Collect verified stage outputs and per-script controller observations from gpu2."""

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = sys.argv[1]
assert STAGE.startswith("vhReceiver") and STAGE.isalnum()
REMOTE = f"experiments/eai_igibson_replay/{STAGE}"
probe = r"""
from pathlib import Path
import json
folder=Path('batch/virtualhome/reconstructed30')
def record(k):
    before=Path('../vhInteractMain')/folder
    def binding(path):
        repair=json.loads((path/(k+'.repair.json')).read_text())
        return {key:repair[key] for key in ('indices','native_commands','drives','insertions','action_plan','before_routes','slot_requests','keyboard_links','bookmark_proxies') if key in repair}
    old=binding(before)
    new=binding(folder)
    assert len(old["indices"])==len(new["indices"]),k
    def events(path):
        file=path/(k+'.audit')
        return [s for s in file.read_text().splitlines() if s.split('\t')[0] in
          ('book-rest','sheet-end','sheet-test','sheet-position','sheet-released','bookmark-size','reading-slot','meter-height','receiver-part','flap-bind','flap-sweep','input-ack','keyboard-bind','put-search','blocked-placement','basin-crossing','port-test','read-view','wear-bind','wear-site','wear-verified','planner-step','release-hand','reachable-target','search-origin','search-result','view-owner','live-start','live-motion','live-end','parcel-hit','wrap','resume','shelf-visible','shelf-extracted','live-sight','view-target','view-first',
           'reroute','missing-switch','drive-complete','planned-after-open','positions','selection')] if file.exists() else []
    return dict(binding=new,before=events(before),after=events(folder),
                before_prefix=events(before/'prefix'),after_prefix=events(folder/'prefix'))
data={k:record(k) for k in json.load(open("requested.json"))}
print(json.dumps(data))
"""
summary = subprocess.run(
    ["ssh", "-o", "BatchMode=yes", "gpu2", f"cd {REMOTE} && python3 -"],
    text=True,
    input=probe,
    capture_output=True,
    check=False,
)
if summary.returncode:
    raise RuntimeError(summary.stderr)
records = json.loads(summary.stdout)
assert len(records) == 10
(HERE / "observations.json").write_text(
    json.dumps(records, indent=2) + "\n", encoding="utf8"
)
files = ["results.jsonl", "build.log", "stages.json"]
if "--observations-only" not in sys.argv:
    files.extend(["calibrated-reconstruction.json", "trial-results.jsonl"])
subprocess.run(
    ["scp", "-q", *[f"gpu2:{REMOTE}/{name}" for name in files], str(HERE)], check=True
)
