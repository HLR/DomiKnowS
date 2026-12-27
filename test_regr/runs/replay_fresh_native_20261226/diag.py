from pathlib import Path
import subprocess
root=Path(__file__).parent
source=(root/'lift.sh').read_text().replace('lift43_', 'diag43_')
extra="""s=s.replace('for center in centers:', '''if schedule.get("loads")==["food_egg_1004"] and n==0:
                        print("START",init,"end",end,flush=True)
                        for o in fixed:
                            aa,bb=map(np.asarray,p.getAABB(o))
                            if np.all(bb>[-4,.7,-3.6]) and np.all(aa<[-2.8,1.7,-1.7]):
                                print("BOX",fixed[o],aa.round(3),bb.round(3),flush=True)
                        raise SystemExit
                    for center in centers:''')
"""
source=source.replace("src.write_text(s)",extra+"src.write_text(s)")
(root/'diag.sh').write_text(source)
subprocess.run(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay && bash -s'],input=source.encode(),check=True)
