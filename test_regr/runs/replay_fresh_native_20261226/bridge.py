from pathlib import Path
import subprocess
root=Path(__file__).parent
source=(root/'lift.sh').read_text().replace('lift43_', 'bridge43_')
extra="""s=s.replace('for center in centers:', '''if schedule.get("loads")==["food_egg_1004"]:
                        centers = [(low+high-l-h)/2+span*[x,0,z] for x in (-.20,-.15,-.10,0) for z in (.22,.32,.4,.12,0,-.2)] + centers
                    for center in centers:''')
s=s.replace('for dx, lift in', '''if schedule.get("loads") in (["food_egg_1004"],[]):
                            if blocked_waypoint(p,body,fixed,target):continue
                            for lift in (.175,.225,.125):
                                for left in (.18,.205,.235,.265):
                                    at=target.copy()
                                    at[1]+=lift
                                    bridge=at.copy()
                                    bridge[0]=low[0]+left+end[0]-(l[0]+h[0])/2
                                    bridge[2]=low[2]+.18+end[2]-(l[2]+h[2])/2
                                    far=bridge.copy()
                                    far[2]=low[2]-1.18
                                    near=np.array(init)
                                    near[2]=far[2]
                                    yield support,a,b,(low,high),[init,near,far,bridge,at,target],"around"
                        for dx, lift in''')
s=s.replace('for depth in (1.3, 1.6,.7,.4):','for depth in (1.3,):')
src.write_text(s)"""
source=source.replace("src.write_text(s)",extra)
(root/'bridge.sh').write_text(source)
subprocess.run(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay && bash -s'],input=source.encode(),check=True)
