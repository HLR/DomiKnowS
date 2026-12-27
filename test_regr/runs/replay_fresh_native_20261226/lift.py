from pathlib import Path
import subprocess
root=Path(__file__).parent
base=root.parent/'replay_native_vh43_20261225'
source=(base/'rot.sh').read_text().replace('rot43_', 'lift43_').replace('slots43_fVl9Fq','rot43_1A48q3').replace('["837_2","487_1"]','["837_2"]')
source=source.replace("src.write_text(s)", """s=s.replace('for dx in (0, -0.12, -0.2):','for dx, lift in [(0,.025),(0,.065),(-.08,.085),(.08,.08),(0,.11),(-.15,.095),(-.2,.025)]:').replace('at[1] += 0.025','at[1] += lift')
s=s.replace('for depth in (1.3, 1.6):','for depth in (1.3, 1.6,.7,.4):')
s=s.replace('if reserved or required:', 'if reserved or required or receiver == "freezer":')
s=s.replace('for center in centers:', '''if schedule.get("loads")==["food_egg_1004"]:
                        print("bounds",low, high,"dims",h-l,"span",span,flush=True)
                    for center in centers:''')
src.write_text(s)""")
(root/'lift.sh').write_text(source)
subprocess.run(['ssh','-o','ProxyCommand=ssh -o BatchMode=yes -o HostName=100.93.208.29 -o HostKeyAlias=cracow.ihmc.us -W %h:%p cracow','gpu2','cd experiments/eai_igibson_replay && bash -s'],input=source.encode(),check=True)
