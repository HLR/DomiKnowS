from pathlib import Path
import subprocess,hashlib,time,tarfile,json
d=Path(__file__).parent
for attempt in range(650):
    lines=(d/'operations.sh.log').read_text().splitlines()
    if lines and lines[-1].endswith('  operation.tgz'):break
    time.sleep(3)
else:raise TimeoutError()
tar=d/'operation.tgz'
subprocess.run(['scp','-q','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2:'+lines[0]+'/operation.tgz',str(tar)],check=True)
assert hashlib.sha256(tar.read_bytes()).hexdigest()==lines[-1].split()[0]
dest=d/'operations'
with tarfile.open(tar) as f:f.extractall(dest,filter='data')


