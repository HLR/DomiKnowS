from pathlib import Path
import subprocess,sys
d=Path(__file__).parent
src=d.parent/'domiknows/embodiedAgent/unity'
s=(d/'alternate.sh').read_text().replace('turn44_uMzMuS/reach','pose44_c4W6Fr/40').replace("('341_1','4'),","")
s=s[:s.index('def edit(')]+s[s.index('from domiknows.embodiedAgent.unity.fixture_evidence'):]
files=['fixture_trials','calibrated_fixtures','grasp_trials']
copy=''.join(f"cat >domiknows/embodiedAgent/unity/{name}.py <<'ENDPY'\n"+(src/f'{name}.py').read_text()+"\nENDPY\n" for name in files)
s=s.replace("python -u - <<'PY'",copy+"python -u - <<'PY'")
s+="""
tar -czf release.tgz calibrated-reconstruction.json trial-results.jsonl -C batch/virtualhome/reach 772_1-op17.audit 772_1-op17.repair.json 772_1-op17.graph.gz 772_1-op17.ftaa_script.txt 772_1-op17.json 772_1-op17.tsv.gz
sha256sum release.tgz
"""
(d/'rebuild.sh').write_text(s)
subprocess.run([sys.executable,str(d/'remote.py'),'rebuild.sh'],check=True)
