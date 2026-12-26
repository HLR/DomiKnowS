from pathlib import Path
import subprocess,sys
d=Path(__file__).parent
kind=sys.argv[1]
script="""set -eu
source activate.sh
stage=$(mktemp -d "$R/routes44_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../vh44/domiknows .
cp ../vh44/calibrated-reconstruction.json .
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration batch results.jsonl;do ln -s "$R/vh44/$file" .;done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"""
script+=(d/(kind+".sh")).read_text()
script+="""
sha256sum calibrated-reconstruction.json
cat trial-results.jsonl
"""
subprocess.run(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay && bash -s'],input=script.encode(),check=True)
