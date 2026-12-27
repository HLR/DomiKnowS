import json,sys,hashlib,urllib.request,io,zipfile,struct,zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replay_native_flask_20261225"))
from inspect_native import fetch,sha
d=Path(__file__).parent
url="https://huggingface.co/datasets/jirufengyu/VLABench_assets/resolve/9723a6b75cba70cd368c97a9ab17399a191deaff/obj.zip"
import struct,zipfile,io
def get(r):
 with urllib.request.urlopen(urllib.request.Request(url,headers={"Range":"bytes="+r}),timeout=30) as resp:
  print(resp.status,resp.headers.get("Content-Range"))
  assert resp.status==206
  return resp.read()
end=get("-65536")
size,offset=struct.unpack_from('<QQ',end,len(end)-58)
data=get(f'{offset}-')
z=zipfile.ZipFile(io.BytesIO(data))
files=[i for i in z.infolist() if '/tube/flask/' in i.filename]

native=json.loads((Path(__file__).resolve().parent.parent / "replay_native_flask_20261225" / "asset-review.json").read_text())
selected=[f for f in files if 'collision' not in f.filename and not f.is_dir()]
archive={}
start=min(f.header_offset for f in selected)
stop=max(f.header_offset+f.compress_size+512 for f in selected)
block=get(f"{offset+start}-{offset+stop-1}")
for f in selected:
 p=f.header_offset-start
 nl,xl=struct.unpack_from('<HH',block,p+26)
 p+=30+nl+xl
 comp=block[p:p+f.compress_size]
 raw=zlib.decompress(comp,-15) if f.compress_type==8 else comp
 assert zlib.crc32(raw)==f.CRC
 name=f.filename.split('/')[-1]
 if name.endswith('.obj'):assert sha(raw)==native["mesh_sha256"][name]
 if name=='flask.xml':assert sha(raw)==native["sha256"]
 archive[name]=dict(date=f.date_time,sha256=sha(raw),bytes=len(raw))
print(archive)
candidate=json.loads(fetch("https://api.sketchfab.com/v3/models/5710704e171340db8d69de4dfa912aec"))
fields={k:candidate[k] for k in ("name","viewerUrl","faceCount","vertexCount","description","createdAt","publishedAt")}
fields["author"]=candidate["user"]["displayName"]
fields["tags"]=[x["name"] for x in candidate["tags"]]
summary=dict(archive=url,files=archive,possible_component=fields)
(d/"provenance.json").write_text(json.dumps(summary,indent=2))

