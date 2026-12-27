import sys,json,concurrent.futures as cf
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay_native_flask_20261225"))
from inspect_native import fetch,hf,sha
d=Path(__file__).parent
import numpy as np
r=json.loads(fetch('https://huggingface.co/api/datasets/lerobot/vlabench-assets/tree/main/obj/meshes/tube?recursive=true'))
print(ascii([x["path"] for x in r if x["path"].endswith((".xml",".txt",".json",".md",".blend",".glb"))]))
def inspect(i):
 data=fetch(hf+f'flask_{i}.obj')
 assert sha(data)==json.loads((Path(__file__).resolve().parent.parent / "replay_native_flask_20261225" / "asset-review.json").read_text())["mesh_sha256"][f'flask_{i}.obj']
 a=np.array([l.split()[1:] for l in data.splitlines() if l.startswith(b"v ")],float)
 result=dict(mesh=i,vertices=len(a),unique=len(np.unique(a,axis=0)),dimensions=np.ptp(a,axis=0).tolist(),faces=data.count(b"\nf "),sha256=sha(data))
 print(result)
 return result
with cf.ThreadPoolExecutor(3) as pool:(d/'meshes.json').write_text(json.dumps(list(pool.map(inspect,range(3))),indent=2))
