import subprocess,time,sys,concurrent.futures
from pathlib import Path
d=Path(__file__).parent
def run(f):
    for _ in range(160):
        lines=(d/(f+".sh.log")).read_text().splitlines()
        if lines and lines[-1]=='181_2 completed':break
        if lines and lines[-1].endswith('unsuccessful'):return
        time.sleep(2)
    else:return
    file=f+"motion.sh"
    script=(d/"swapmotion.sh").read_text().replace("swap47_fxrRJl",lines[0].split("/")[-1]).replace('str(r.get(\'measurement\',{}).get("carried"))','r.get("measurement",{}).get("avatar_clear"),str(r.get("measurement",{}).get("carried"))')
    (d/file).write_text(script)
    with (d/(file+".log")).open("w") as log:
        subprocess.run([sys.executable,d/"remote.py",file],stdout=log,check=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(run,["door","microwave","sink","table"]))

