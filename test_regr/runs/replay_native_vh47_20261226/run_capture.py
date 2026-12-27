from pathlib import Path
import subprocess,shlex,json,time,sys
root=Path(__file__).parent
stage="mechanics_20261226_"+str(int(time.time()))
(root/"stage.txt").write_text(stage)
base="experiments/eai_igibson_replay"
assert len(json.loads((root/"jobs.json").read_text()))==98
def ssh(cmd):
    subprocess.run(["ssh","-o","ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow","-o","BatchMode=yes","gpu2","bash -c "+shlex.quote("cd "+base+" && "+cmd)],check=True)
ssh("mkdir "+stage)
subprocess.run(["scp","-o","ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow","-q",str(root/"jobs.json"),str(root/"capture.py"),str(root/"follow_controller.py"),"gpu2:"+base+"/"+stage+"/"],check=True)
ssh(f"""source <(head -n 6 reset.sh) && export CUDA_VISIBLE_DEVICES=6 GIBSON_DEVICE_ID=6 && seq 0 97 | xargs -P 5 -n1 bash -c 'timeout 300 python -u {stage}/capture.py "$0" > {stage}/"$0".log 2>&1; echo "$0" "$?"'""")




