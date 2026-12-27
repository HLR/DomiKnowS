from pathlib import Path
import subprocess,hashlib,time
d=Path(__file__).resolve().parent
raw=d/'vh47verified'
raw.mkdir(exist_ok=True)
opts=['-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow']
base='experiments/eai_igibson_replay/vh47verified/'
files='calibrated-reconstruction.json scripts13.json trial-results.jsonl results.jsonl'
for i in range(130):
    status=subprocess.run(['ssh',*opts,'gpu2',f'cd {base} && wc -l full.log && ls *.done | xargs && if test -s trial-results.jsonl && test -s calibrated-reconstruction.json && (test -f rebuild.done || test -f compare.done || test -s replay/calibrated-reconstruction.json);then sha256sum {files};else tail -1 rebuild.log 2>/dev/null;exit 3;fi'],capture_output=True,text=True)
    print(time.asctime(),status.stdout,flush=True)
    if status.returncode==0:break
    time.sleep(30)
else:raise TimeoutError()
for line in status.stdout.splitlines()[-4:]:
    h,f=line.split()
    assert f in files.split()
    subprocess.run(['scp','-q',*opts,'gpu2:'+base+f,str(raw/f)],check=True)
    assert hashlib.sha256((raw/f).read_bytes()).hexdigest()==h
assert (raw/'scripts13.json').read_bytes()==(d.parent/'replay_native_vh46_20261226/vh46cal/scripts13.json').read_bytes()


