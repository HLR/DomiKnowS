python -u - <<'PY'
from pathlib import Path
p=Path("domiknows/embodiedAgent/unity/loading.py")
s=p.read_text()
needle="                span = high - low - (h - l)"
assert needle in s
s=s.replace(needle,needle+'\n                print("FIT",receiver,low, high, h-l,span,flush=True)')
p.write_text(s)
from domiknows.embodiedAgent.unity.fixture_trials import build
build(".",["961_1","190_1","487_1","826_1"])
PY
