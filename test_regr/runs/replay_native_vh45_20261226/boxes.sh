set -eu
source activate.sh
stage=$(mktemp -d "$R/boxes45_XXXXXX")
cd "$stage"
cp -r ../debug45_ozj4CW/. .
sed -i '/^    samples = 0$/a\    print("initial",p.getAABB(body));print(*[(fixed[o],p.getAABB(o)) for o,_ in p.getOverlappingObjects((-.6,.8,-2.8),(.2,1.3,-1.7)) if o in fixed],sep="\\n");raise SystemExit' domiknows/embodiedAgent/unity/loading.py
python -u check.py
