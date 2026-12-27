from pathlib import Path
import subprocess
cmd="cd experiments/eai_igibson_replay\n"+Path(__file__).with_suffix(".sh").read_text()
subprocess.run(["ssh","-o","BatchMode=yes","gpu2","bash -s"],input=cmd.encode(),check=True)
