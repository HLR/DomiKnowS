from pathlib import Path
import subprocess,sys,shlex
cmd='cd ~/experiments/eai_igibson_replay && source <(head -n 6 reset.sh) && export CUDA_VISIBLE_DEVICES=0 GIBSON_DEVICE_ID=0 && python -u -'
subprocess.run(["ssh","-o","BatchMode=yes","gpu2","bash -c "+shlex.quote(cmd)],input=Path(__file__).with_name(sys.argv[1]+'.py').read_bytes(),check=True)
