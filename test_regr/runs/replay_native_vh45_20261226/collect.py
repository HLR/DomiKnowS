from pathlib import Path
import subprocess,hashlib,time,zipfile
d=Path(__file__).resolve().parent
raw=d/'raw'
opts=['-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow']
base='experiments/eai_igibson_replay/vh45/'
for i in range(120):
    if (d/'release/trial-results.jsonl').is_file(): break
    time.sleep(10)
else: raise TimeoutError()
subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(d/'final.ps1'),'eai'],check=True)
archive='vh45-evidence.zip'
for i in range(50):
    status=subprocess.run(['ssh',*opts,'gpu2',f'cd {base} && test -s {archive} && sha256sum {archive}'],capture_output=True,text=True)
    if status.returncode==0:
        subprocess.run(['scp','-q',*opts,'gpu2:'+base+archive,str(d/archive)],check=True)
        if hashlib.sha256((d/archive).read_bytes()).hexdigest()==status.stdout.split()[0]:
            with zipfile.ZipFile(d/archive) as z:
                assert z.testzip() is None
                for f in ('scripts13.json','calibrated-reconstruction.json','trial-results.jsonl'):
                    assert (raw/f).read_bytes()==z.read(f)
                z.extractall(raw)
                print(status.stdout,flush=True)
                break
    time.sleep(25)
else:raise TimeoutError()
