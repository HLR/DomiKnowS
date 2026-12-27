from pathlib import Path
import subprocess
root=Path(__file__).parent
source=(root/'lift.sh').read_text().replace('lift43_', 'scan43_')
source=source.replace('src.write_text(s)',"""s=s.replace('for center in centers:', '''if schedule.get("loads")==["food_egg_1004"] and n in (0,1,2):
                        from collections import Counter
                        from itertools import product
                        cnt=Counter()
                        for x,z in product(np.linspace(-.49,.49,41),repeat=2):
                            tp=end.copy()
                            tp[3:7]=q
                            tp[:3]+=(low+high-l-h)/2+span*[x,0,z]
                            tp[1]=end[1]+b[1]-l[1]+.004
                            p.resetBasePositionAndOrientation(body,tp[:3],q)
                            if overlaps(np.asarray(p.getAABB(body)),reserved):
                                cnt["reserved"]+=1
                                continue
                            hits=[str(fixed[o]) for o,_ in p.getOverlappingObjects(*p.getAABB(body)) or () if o in fixed and p.getClosestPoints(body,o,.0021)]
                            if not hits and not blocked_waypoint(p,body,fixed,tp):
                                if cnt['free']<2: print('FREE',x,z,tp,flush=True)
                                cnt['free']+=1
                            else:cnt[tuple(hits)]+=1
                        print('scan',n,cnt.most_common(10),flush=True)
                    for center in centers:''')
s=s.replace('for dx, lift in [', 'for dx, lift in [').replace('for depth in (1.3, 1.6,.7,.4):','for depth in (1.3,):')
src.write_text(s)""")
(root/'scan.sh').write_text(source)
subprocess.run(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay && bash -s'],input=source.encode(),check=True)
