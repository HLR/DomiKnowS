set -eu
cd vh46cal
for i in {1..70}; do
date +%T
wc -l full.log
ls *.done 2>/dev/null|xargs || true
if test -f rebuild.log;then tail -2 rebuild.log;fi
if test -f compare.done;then break;fi
sleep 45
done
