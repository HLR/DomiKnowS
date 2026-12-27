set -eu
source activate.sh
stage=$(mktemp -d "$R/doors47_XXXXXX")
cd "$stage"
pwd
cp ../vh47route/batch/virtualhome/route-selection.json .
for mode in vh47cal vh47calroute1 vh47calroute2 vh47calroute3;do
 mkdir "$mode"
 cp ../"$mode"/batch/virtualhome/reconstructed30/650_2.* "$mode"/
done
tar -czf release.tgz vh47* route-selection.json
sha256sum release.tgz
