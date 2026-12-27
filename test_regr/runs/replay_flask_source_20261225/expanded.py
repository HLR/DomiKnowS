"""Stream Objaverse annotations and find candidate source geometry."""
from pathlib import Path
import json,gzip,sys,re,concurrent.futures as cf
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay_native_flask_20261225"))
from inspect_native import fetch,sha
d=Path(__file__).parent
repo="https://huggingface.co/datasets/allenai/objaverse"
index=json.loads(fetch(repo.replace("/datasets/","/api/datasets/")+"/tree/main/metadata"))
def search(item):
    data=fetch(repo+"/resolve/main/"+item["path"])
    assert sha(data)==item["lfs"]["oid"]
    rows=json.loads(gzip.decompress(data))
    hits=[]
    for uid,r in rows.items():
        f,v=r["faceCount"],r["vertexCount"]
        keywords=' '.join([r["name"],r["description"] or ""]+[t['name'] for t in r['tags']])
        if f in (266496,284044,17548) or v in (147675,138297) or (f>=266496 and re.search(r'flask|laborator|chemi[sc]|erlenmeyer|retort|beaker|kolben|qu.mica|chimie|labware|glassware|[Ll]ab\b|烧瓶|实验室',keywords,re.I)):
            hits.append(dict(uid=uid,shard=item['path'],name=r['name'],faces=f,vertices=v,url=r['viewerUrl'],author=r['user']['displayName']))
    return len(rows),hits
total=0
with cf.ThreadPoolExecutor(7) as pool, (d/"expanded.jsonl").open("w",encoding="utf8") as out:
    jobs={pool.submit(search,x):x for x in index}
    for future in cf.as_completed(jobs):
        try:
            n,hits=future.result()
            total+=n
            for hit in hits:print(json.dumps(hit),file=out,flush=True)
            print(total,jobs[future]["path"],len(hits))
        except Exception as e:print("error",jobs[future]["path"],str(e)[:150])



