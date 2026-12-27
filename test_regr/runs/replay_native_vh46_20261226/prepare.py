from pathlib import Path
import zlib,base64
u=Path("replay_native_vh46_20261226")
p=Path("domiknows/embodiedAgent/unity")
s=(u/"initial/operations.sh").read_text()
files=[(f,"dfa/"+f.as_posix()) for f in p.glob("*.py")]
files.append((u/'raw/calibrated-reconstruction.json','replay/calibrated-reconstruction.json'))
s=s[:s.index('Path(')] + ''.join(f"Path('{target}').write_bytes(zlib.decompress(base64.b64decode({base64.b64encode(zlib.compress(file.read_bytes()))!r})))\n" for file,target in files)+"PY\n"+s[s.index('sha256sum replay/'):]
(u/'op2.sh').write_text(s)
(u/'get2.py').write_text((u/'getops.py').read_text().replace('operations.sh.log','op2.sh.log'))
