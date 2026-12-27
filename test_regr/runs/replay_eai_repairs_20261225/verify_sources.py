"""Verify every atom of both translated goals using independently published targets."""
from pathlib import Path
import ast, hashlib, json, os, re, sys
root = Path(__file__).parent
source = Path(sys.argv[1]) if len(sys.argv)>1 else Path(os.environ["TEMP"])/"eai-beh.json"
assert hashlib.sha256(source.read_bytes()).hexdigest()=="9497e15707608145e272090a42525985cd70b2682684a27633bfcf3377761ba1"
prompts = {r["identifier"]:r["llm_prompt"] for r in json.loads(source.read_text(encoding="utf8"))}
proof = {}
def entity(s):
    return re.sub(r"_(\d+)$",r".\1",s)
for key, data in json.loads((root/"clauses.json").read_text()).items():
    if not data["goal_changed"]:
        continue
    target = prompts[key].rsplit("Your task:",1)[1].split("target environment state:")[1].split("interactable objects:")[0]
    clauses = []
    for line in target.strip().splitlines():
        terms = ast.literal_eval(line.strip())
        if terms[0]=="and":
            terms=terms[1:]
        for i in range(0,len(terms),3):
            p,a,b = terms[i:i+3]
            clauses.append(f"{p}({entity(a)}, {entity(b)})")
    assert sorted(clauses)==sorted(data["new_goal"].split(" and "))
    assert data["original_goal_on_repair"]["failed_clauses"]
    proof[key]=dict(target=target.strip(),translated=clauses)
assert len(proof)==2
(root/"source_goals.json").write_text(json.dumps(proof,indent=2))
print("Verified",sum(len(p["translated"]) for p in proof.values()),"atoms across both upstream targets")
