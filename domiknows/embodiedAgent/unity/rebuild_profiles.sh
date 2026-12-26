#!/usr/bin/env bash
# Default to the historical profile. Use --v10 for vh35 or --v11 for vh36.
# Run in the stage root with its package tree and immutable inputs.
set -euo pipefail
case "${1:-}" in
    --v10|--v11|--v12|--v13|--v14|--v15|--v16|--v17|--v18|--v19) test -s calibration/standalone.jsonl && test -d batch/virtualhome/grip || exit 2 ;;
    "") ;;
    *) echo "Expected --v10, --v11, --v12, --v13, --v14, --v15, --v16, --v17, --v18, --v19 or no arguments" >&2; exit 2 ;;
esac
V=batch/virtualhome
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python - <<'PY'
from pathlib import Path
import json
base=Path("batch/virtualhome")
plans=json.loads(Path("scripts13.json").read_text())
for source,count in [("reconstructed30",207),("isolated30",87),("appliance30",29),("bounded30",9),("extra",80)]:
    rows=[json.loads(path.read_text()) for path in sorted((base/source).glob("*[0-9].json"))]
    if len(rows)!=count or any(r["key"] not in plans for r in rows):
        raise ValueError("Incomplete trace set "+source)
    if source=="reconstructed30":
        if {r["key"] for r in rows}!=plans.keys():
            raise ValueError("Wrong episodes")
        Path("results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
PY
if [[ "${1:-}" == --v19 ]]; then
    python -m domiknows.embodiedAgent.unity.asset_trials
    python -m domiknows.embodiedAgent.unity.insert_trials
fi
python bench.py "$V" ids.json --v7 > model.json
python inventory.py "$V" ids.json items.json --v7 > snapshot.json
python archive.py "$V/legacy" legacy.jsonl snapshot.json > run_manifest.json
python materials.py calibration.tsv > materials.json
python fixture_evidence.py "$V" prior.csv scripts13.json > probes.json
python historical.py "$V" first.unity probes.json > historical.jsonl
python transfer_inventory.py "$V" probes.json > transfer.jsonl
# Some Bullet builds emit a trailing argv line on standard output.
if [[ "${1:-}" == --v16 || "${1:-}" == --v17 || "${1:-}" == --v18 || "${1:-}" == --v19 ]]; then
    python -m domiknows.embodiedAgent.unity.parallel_replay coverage
else
    python coverage_audit.py "$V" items.json --v7 | sed '/^argv\[0\]=$/d' > coverage.jsonl
    python motion_audit.py "$V" coverage.jsonl > angles.jsonl
fi
python -m domiknows.embodiedAgent.unity.validation_profiles .
if [[ "${1:-}" == --v16 || "${1:-}" == --v17 || "${1:-}" == --v18 || "${1:-}" == --v19 ]]; then
    python -m domiknows.embodiedAgent.unity.parallel_replay trials
elif [[ "${1:-}" == --v10 || "${1:-}" == --v11 || "${1:-}" == --v12 || "${1:-}" == --v13 || "${1:-}" == --v14 || "${1:-}" == --v15 ]]; then
    python -m domiknows.embodiedAgent.unity.fixture_trials .
fi
