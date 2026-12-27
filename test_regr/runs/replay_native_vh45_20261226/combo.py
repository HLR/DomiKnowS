from pathlib import Path
import subprocess,hashlib,time,tarfile,json
d=Path(__file__).parent
for attempt in range(650):
    lines=(d/'pack.sh.log').read_text().splitlines()
    if lines[-1].endswith('  receipts.tgz'):break
    time.sleep(3)
else:raise TimeoutError()
tar=d/'combined.tgz'
subprocess.run(['scp','-q','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2:'+lines[0]+'/receipts.tgz',str(tar)],check=True)
assert hashlib.sha256(tar.read_bytes()).hexdigest()==lines[-1].split()[0]
dest=d/'combined'
with tarfile.open(tar) as f:f.extractall(dest,filter='data')
for line in (dest/'trial-results.jsonl').read_text().splitlines():
    r=json.loads(line)
    print(r['plan'],r['index'],r['source'],r['passed'],(r.get('measurement') or {}).get('settled'))


