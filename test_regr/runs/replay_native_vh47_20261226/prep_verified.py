from pathlib import Path
import zlib,base64
u = Path(__file__).resolve().parent / "verified"
p=Path("domiknows/embodiedAgent/unity")
s=(u/"initial/operations.sh").read_text()
files=[(f,"dfa/"+f.as_posix()) for f in p.glob("*.py")]
files.append((u/"vh47route/results.jsonl","replay/results.jsonl"))
files.append((u/"vh47route/scripts13.json","replay/scripts13.json"))
files.append((u/'final/calibrated-reconstruction.json','replay/calibrated-reconstruction.json'))
s=s.replace('vh45/dfa','vh47route/dfa').replace('../vh45/replay/','../vh47route/replay/').replace('../vh45/run-audit.sh','../vh47route/run-audit.sh').replace('../vh45/replay.sh','../vh47route/replay.sh')
s=s[:s.index('Path(')] + ''.join(f"Path('{target}').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(file.read_bytes()))!r})))\n" for file,target in files)+"PY\n"+s[s.index('sha256sum replay/'):]
(u/'finalops.sh').write_text(s)
(u/'getfinal.py').write_text((u/'getops.py').read_text().replace('operations.sh.log','finalops.sh.log').replace('operation.tgz','operation.tgz').replace("d/'operations'","d/'finalops'"))




