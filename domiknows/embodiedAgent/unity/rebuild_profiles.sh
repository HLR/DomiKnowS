#!/usr/bin/env bash
# Rebuild planning profiles from completed --v9 Unity traces on gpu2.
# Run from the vh34 stage with its package tree and immutable input files.
set -euo pipefail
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
python bench.py "$V" ids.json --v7 > model.json
python inventory.py "$V" ids.json items.json --v7 > snapshot.json
python archive.py "$V/legacy" legacy.jsonl snapshot.json > run_manifest.json
python materials.py calibration.tsv > materials.json
python fixture_evidence.py "$V" prior.csv scripts13.json > probes.json
python historical.py "$V" first.unity probes.json > historical.jsonl
python transfer_inventory.py "$V" probes.json > transfer.jsonl
# Some Bullet builds emit a trailing argv line on standard output.
python coverage_audit.py "$V" items.json --v7 | sed '/^argv\[0\]=$/d' > coverage.jsonl
python motion_audit.py "$V" coverage.jsonl > angles.jsonl
python -m domiknows.embodiedAgent.unity.validation_profiles .
