from pathlib import Path
import subprocess,hashlib,time,tarfile,json
d=Path(__file__).parent
for attempt in range(1500):
    lines=(d/'selected.sh.log').read_text().splitlines()
    if lines and lines[-1].endswith('  release.tgz'):break
    time.sleep(3)
else:raise TimeoutError()
tar=d/'selected.tgz'
subprocess.run(['scp','-q','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2:'+lines[0]+'/release.tgz',str(tar)],check=True)
assert hashlib.sha256(tar.read_bytes()).hexdigest()==lines[-1].split()[0]
dest=d/'selected'
with tarfile.open(tar) as f:f.extractall(dest,filter='data')






