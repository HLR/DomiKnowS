set -eu
source activate.sh
stage=$(mktemp -d "$R/support42_XXXXXX")
echo "$stage"
cd "$stage"
cp -r ../vh42/domiknows .
cp ../vh41/base-calibrated.json calibrated-reconstruction.json
for file in angles.jsonl historical.jsonl scripts13.json coverage.jsonl calibration batch results.jsonl;do ln -s "$R/vh41/$file" .;done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m domiknows.embodiedAgent.unity.fixture_trials .
sha256sum calibrated-reconstruction.json
wc -l trial-results.jsonl
