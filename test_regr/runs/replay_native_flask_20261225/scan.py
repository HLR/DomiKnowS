import urllib.request,sys,concurrent.futures as cf,re
url="https://huggingface.co/datasets/SeonghoonYu/VLABench_assets/resolve/e5793eb9af41483c990534f542a572d0f0f81501/VLABench_assets.tar"
def fetch(start,length):
 for retry in range(3):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={"Range":f"bytes={start}-{start+length-1}"}),timeout=25) as r:
    assert r.headers["Content-Range"].startswith(f"bytes {start}-")
    data=r.read(length)
    assert len(data)==length
    return data
  except Exception as e:
   if retry==2:raise
def probe(n):
 try:
  start=int(n*1048576)
  x=fetch(start,1048576)
  entries=[(start+m.start(),m.group().decode(errors="replace")) for m in re.finditer(rb'assets/[^\0\n]{1,140}',x) if m.start()%512==0]
  print(n,len(entries),entries[:1],entries[-1:] if len(entries)>1 else [],flush=True)
 except Exception as e: print(n,str(e)[:80])
if __name__=="__main__":
 with cf.ThreadPoolExecutor(8) as pool:list(pool.map(probe,range(*map(int,sys.argv[1:]))))

