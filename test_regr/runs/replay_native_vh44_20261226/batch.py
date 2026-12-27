from pathlib import Path
import subprocess
d=Path(__file__).parent
stage=Path((d/'poses.log').read_text().splitlines()[0]).name
assert stage.startswith("pose44_")
source=(d/'alternate.sh').read_text()
source='\n'.join(x for x in source.splitlines() if 'v == "PUTBACK"' not in x)
source=source.replace('turn44_uMzMuS/reach',stage+'/$mode')
source=source.replace('set -eu','set -eu\nmode=$1\nwhile ! test -s "$HOME/experiments/eai_igibson_replay/'+stage+'/$mode/batch/virtualhome/isolated30/772_1-op17.json";do sleep 4; done')
batch="""set -eu
dir=$(mktemp -d "$PWD/retry44_XXXXXX")
echo "$dir"
cat > "$dir/check.sh" <<'SCRIPT'
"""+source+"""
SCRIPT
export dir
printf '%s\\n' 40 65 -65 20 -20 | xargs -P 3 -I% bash -c 'timeout 600 bash "$dir/check.sh" "$1" > "$dir/$1.log" 2>"$dir/$1.err";echo "$1" "$?"' _ %
for f in "$dir"/*.log;do echo "$f";cat "$f";done
"""
(d/'batch.sh').write_text(batch)
subprocess.run([__import__('sys').executable,str(d/'remote.py'),'batch.sh'],check=True)
