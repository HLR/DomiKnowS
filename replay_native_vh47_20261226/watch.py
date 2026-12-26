from pathlib import Path
import subprocess,time,sys
d=Path(__file__).parent
for _ in range(720):
    lines=(d/"allfix.sh.log").read_text().splitlines()
    if len(set(s.split()[0] for s in lines if s.endswith((" completed"," unsuccessful"," timeout"," failed"))))==207:break
    time.sleep(5)
else:raise TimeoutError()
with (d/"archiveall.sh.log").open("w") as stream:
    subprocess.run([sys.executable,d/"remote.py","archiveall.sh"],stdout=stream,check=True)
subprocess.run([sys.executable,d/"getall.py"],check=True)
subprocess.run([sys.executable,d/"unity.py","vh47"],check=True)

