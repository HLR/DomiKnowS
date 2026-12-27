from pathlib import Path
import subprocess,hashlib,zipfile
d=Path(__file__).parent
raw=d/'vh47route'
opts=['-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow']
base='experiments/eai_igibson_replay/vh47route/'
archive='vh47cal-evidence.zip'
h=subprocess.check_output(['ssh',*opts,'gpu2',f'cd {base} && sha256sum {archive}'],text=True).split()[0]
subprocess.run(['scp','-q',*opts,'gpu2:'+base+archive,str(raw/archive)],check=True)
assert hashlib.sha256((raw/archive).read_bytes()).hexdigest()==h
with zipfile.ZipFile(raw/archive) as z:
    assert z.testzip() is None
    for f in ('scripts13.json','calibrated-reconstruction.json','trial-results.jsonl','results.jsonl'):
        assert (raw/f).read_bytes()==z.read(f)
    z.extractall(raw)
print(h)


