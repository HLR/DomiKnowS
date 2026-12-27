"""Inspect public glTF JSON metadata for matching scene components."""
from pathlib import Path
import struct,json,urllib.request,concurrent.futures as cf
d=Path(__file__).parent
def check(row):
    uid=row["uid"]
    url="https://huggingface.co/datasets/allenai/objaverse/resolve/main/glbs/"+Path(row["shard"]).name.split(".")[0]+"/"+uid+".glb"
    def read(start,end):
        with urllib.request.urlopen(urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}"}),timeout=30) as f:
            if f.status!=206: raise ValueError(f.status)
            return f.read(end+1-start)
    try:
        x=read(0,65535)
        assert x.startswith(b'glTF')
        stop=20+struct.unpack_from("<I",x,12)[0]
        if stop>64000000:return dict(uid=uid,error="oversized metadata")
        if stop>len(x):x+=read(len(x),stop-1)
        doc=json.loads(x[20:stop])
        counts=[doc["accessors"][p["indices"]]["count"]//3 if "indices" in p else doc["accessors"][p["attributes"]["POSITION"]]["count"]//3
                for m in doc.get("meshes",[]) for p in m["primitives"]]
        mats={str(m.get("name")) for m in doc.get("materials",[])}
        return dict(uid=uid,largest=max(counts,default=0),total=sum(counts),
                    same_counts=sorted(set(counts)&{284044,266496,16256,1292,17548}),
                    same_labels=sorted(mats&{"Black.001","Chrom.001","Material.002"}))
    except Exception as e:return dict(uid=uid,error=str(e)[:90])
if __name__=="__main__":
    rows=list(map(json.loads,(d/"expanded.jsonl").read_text().splitlines()))
    import re
    rows=[r for r in rows if r["faces"] in (266496,284044,17548) or r["vertices"] in (147675,138297)
          or re.search(r"flask|laborator|chemi[sc]|erlenmeyer|retort|kolben|qu.mica|chimie|labware|glassware|\blab\b|烧瓶|实验室",r["name"],re.I)]
    print("Candidates",len(rows))
    with cf.ThreadPoolExecutor(5) as pool,(d/"components.jsonl").open("w") as out:
        for row in pool.map(check,rows):
            print(json.dumps(row),file=out,flush=True)
            if row.get("error") or row["same_counts"] or row["same_labels"]:print(row)

