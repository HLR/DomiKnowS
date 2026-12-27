from pathlib import Path
import subprocess,gzip
root=Path(__file__).parent
stage=(root/'stage.txt').read_text().strip()
raw=subprocess.check_output(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay/'+stage+' && cat *.jsonl | gzip -c'])
(root/'ig.jsonl').write_bytes(gzip.decompress(raw))


