set -eu
source activate.sh
cd "$R/combined45_nHry8E"
pwd
tar -chzf receipts.tgz calibrated-reconstruction.json trial-results.jsonl -C batch/virtualhome/reach 772_1-op17.audit 772_1-op17.repair.json 772_1-op17.graph.gz 772_1-op17.ftaa_script.txt 772_1-op17.json 772_1-op17.tsv.gz
sha256sum receipts.tgz

