"""Re-run the previous relation schemas under the current framework, without editing project sources."""
import sys, subprocess, re, importlib.util, hashlib, json
from pathlib import Path
rev="c88ace60"
v="test_regr/VLABenchAgentInterface/"
out=Path(__file__).parent
def old(path):
    return subprocess.check_output(["git","show",rev+":"+path]).decode("utf-8-sig")
def snapshot():
    sources={p:old(p) for p in ["domiknows/graph/lcUtils.py"]+[v+n for n in (
        "knowledge/physics_lcs.py","knowledge/poker_lcs.py","knowledge/research_lcs.py",
        "research/monitor.py","official/selection_graph.py")]}
    path=v+"knowledge/complex_lcs.py"
    # Preserve the pre-existing use of shared milestone helpers, absent in HEAD.
    current=Path(path).read_text(encoding="utf8")
    orig=old(path)
    mid=current[current.index("    def guard("):current.index("    rows =")]
    mid=mid.replace(', subject_of("q", "x")','').replace(', destination_of("q", "y")','')
    mid=mid.replace('("q", ', '(')
    mid=mid[:mid.index('    current = scoped_relation')]+orig[orig.index('    current = step'):orig.index('    rules.rule("complex__hammer__predecessor"')]+mid[mid.index('    predecessor(rules, "complex__hammer__predecessor"'):]
    s=orig[:orig.index("    def guard(")]+mid+orig[orig.index("    rows ="):]
    s=s.replace("from domiknows.generation.dfa.predicate_monitor import PredicateEvent","from domiknows.embodiedAgent.milestones import completion, predecessor\nfrom domiknows.generation.dfa.predicate_monitor import PredicateEvent")
    sources[path]=s
    path="domiknows/embodiedAgent/safety.py"
    s=Path(path).read_text(encoding="utf8")
    for name in "hand_empty hand_has_grasp_capacity enclosed_receiver receiver_open receiver_can_contain power_supply_compatible connection_dry device_needs_cord device_connected source_pourable control_operable".split():
        s,n=re.subn(r'predicate\("'+name+r'", operation=operation, \w+=(hand|entity)\)',r'predicate("'+name+r'", \1)',s)
        assert n==1,name
        s=s.replace(name+'("step", "',name+'("')
    for name in "target_supports_action hand_holds same_entity compatible_pair receiver_accepts_contents supports_articulation".split():
        s=s.replace('predicate("'+name+'", operation=operation, ','predicate("'+name+'", ').replace(name+'("step", "',name+'("')
    s=s.replace('predicate("fixture_sweep_clear", operation=operation, skill=action, target','predicate("fixture_sweep_clear", operation=operation, target').replace('fixture_sweep_clear("step", "skill", "target")','fixture_sweep_clear("step", "target")')
    s=s.replace('predicate("device_requires_safe_abort", segment=segment, device=entity)','predicate("device_requires_safe_abort", entity)').replace('device_requires_safe_abort("segment", "device")','device_requires_safe_abort("device")')
    sources[path]=s
    hashes={}
    for path,s in sources.items():
        compile(s,path,"exec")
        f=out/"previous"/path
        f.parent.mkdir(parents=True,exist_ok=True)
        f.write_text(s,encoding="utf8",newline="\n")
        hashes[path]=[hashlib.sha256(b).hexdigest() for b in (f.read_bytes(),Path(path).read_bytes())]
    (out/"before_after_sources.json").write_text(json.dumps(hashes,indent=2))
class Previous:
    def find_spec(self,fullname,path,target=None):
        f=out/"previous"/(fullname.replace(".","/")+".py")
        if f.is_file():
            print("previous",fullname,flush=True)
            return importlib.util.spec_from_file_location(fullname,f)
if __name__=="__main__":
    if sys.argv[1]=="prepare":snapshot()
    else:
        sys.meta_path.insert(0,Previous())
        from test_regr.JointEmbodiedAgentInterface.utils.framework_replay import main
        main()


