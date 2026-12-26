from pathlib import Path
import zlib,base64
u=Path("replay_native_vh46_20261226")
p=Path("domiknows/embodiedAgent/unity")
s=(u/"initial/operations.sh").read_text()
files=[(f,"dfa/"+f.as_posix()) for f in p.glob("*.py")]
files.append((u/"vh46cal/results.jsonl","replay/results.jsonl"))
files.append((u/"vh46cal/scripts13.json","replay/scripts13.json"))
files.append((u/'validated/calibrated-reconstruction.json','replay/calibrated-reconstruction.json'))
s=s.replace('vh45/dfa','vh46cal/dfa').replace('../vh45/replay/','../vh46cal/replay/').replace('../vh45/run-audit.sh','../vh46cal/run-audit.sh').replace('../vh45/replay.sh','../vh46cal/replay.sh')
s=s[:s.index('Path(')] + ''.join(f"Path('{target}').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(file.read_bytes()))!r})))\n" for file,target in files)+"PY\n"+s[s.index('sha256sum replay/'):]
(u/'finalops.sh').write_text(s)
(u/'getfinal.py').write_text((u/'getops.py').read_text().replace('operations.sh.log','finalops.sh.log').replace('operation.tgz','operation.tgz').replace("d/'operations'","d/'finalops'"))
