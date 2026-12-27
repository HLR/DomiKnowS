import subprocess,sys
from pathlib import Path
src=(Path(__file__).parent/sys.argv[1]).read_text()
subprocess.run(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay && bash -s'],input=src.encode(),check=True)


