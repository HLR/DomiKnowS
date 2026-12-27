from test_regr.EmbodiedAgentInterface.dataset import _load_cached_hf_rows
from pathlib import Path
import csv,json
d=Path(__file__).parent
pending={r["reference"] for r in csv.DictReader((d.parent/"replay_native_vh44_20261226"/"pending.csv").open()) if r['benchmark']=='VirtualHome'}
for row in _load_cached_hf_rows("virtualhome",None):
    if row["task_id"] in pending:print(row["task_id"],row.get('tl_goal'))
