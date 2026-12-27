set -eu
source activate.sh
stage=$(mktemp -d "$R/held_receipt_XXXXXX")
cd "$stage"
pwd
mkdir meter inputs
cp ../faces46_El5XcX/batch/virtualhome/isolated30/397_1-op6.* meter/
cp ../vh46cal/batch/virtualhome/inputs/397_1.json inputs/
cp ../faces46_El5XcX/LiveActions.cs .
tar -czf held.tgz meter inputs LiveActions.cs
sha256sum held.tgz
