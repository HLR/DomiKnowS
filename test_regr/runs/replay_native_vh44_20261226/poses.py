from pathlib import Path
import subprocess
d=Path(__file__).parent
base=(d/'turn.sh').read_text().replace('turn44_', 'pose44_').replace('for mode in reach;do','for mode in 40 65 -65 20 -20;do').replace('("772_1",17),("190_1",6),("487_1",6),("826_1",9)','("772_1",17)').replace("    python - <<'PY'","    python - \"$mode\" <<'PY'\nimport sys").replace("'-40f,40f,-55f,55f,-30f,30f,-20f,20f,0f'","sys.argv[1]+'f'").replace("p.write_text(s)",'''s=s.replace("if(item && nav && nav.isOnNavMesh){","if(line!=1 && line!=16)yield break;\\n        if(item && nav && nav.isOnNavMesh){")
p.write_text(s)''')
base=base[:base.index('    export VH_PREDECESSORS')]+"""
done
export VH_PREDECESSORS=0 VH_WRIST=2
for i in 0 1;do
    printf '%s\\n' 40 65 -65 20 -20 | xargs -P 3 -I% bash "$stage/%/worker.sh" "$i" --v18 --isolated
done
"""
(d/'poses.sh').write_text(base)
subprocess.run([__import__('sys').executable,str(d/'remote.py'),'poses.sh'],check=True)
