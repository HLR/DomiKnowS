from pathlib import Path
import subprocess,shlex,json,time,sys
root=Path(__file__).parent
stage="mechanics_20261225_"+str(int(time.time()))
(root/"assetstage.txt").write_text(stage)
base="experiments/eai_igibson_replay"
assert len(json.loads((root/"assets.json").read_text()))==92
def ssh(cmd):
    subprocess.run(["ssh","-o","BatchMode=yes","gpu2","bash -c "+shlex.quote("cd "+base+" && "+cmd)],check=True)
ssh("mkdir "+stage)
subprocess.run(["scp","-q",str(root/"assets.json"),str(root/"assets.py"),"gpu2:"+base+"/"+stage+"/"],check=True)
ssh(f"""source <(head -n 6 reset.sh) && export CUDA_VISIBLE_DEVICES=4 GIBSON_DEVICE_ID=4 && seq 0 91 | xargs -P 5 -n1 bash -c 'timeout 240 python -u {stage}/assets.py "$0" > {stage}/"$0".log 2>&1; echo "$0" "$?"'""")
