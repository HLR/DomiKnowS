set -eu
cd ~/experiments/eai_igibson_replay
source activate.sh
cd vh39verify161
cp ../vh39/{legacy,attempts,intervals,approach}.jsonl .
cp -a ../vh39/calibration .
for i in $(seq 1 100); do
  count=$(ls batch/virtualhome/reconstructed30/*[0-9].json |wc -l)
  echo "$count/207"
  if [[ $count == 207 ]];then break;fi
  sleep 10
done
test "$count" = 207
sleep 6
bash rebuild_profiles.sh --v14
echo BUILT
