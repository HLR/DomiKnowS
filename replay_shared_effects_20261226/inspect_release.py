"""Identify the changed fact in VirtualHome 31_1 by reproducing both fingerprints."""
import sys
import json
from dataclasses import replace
from .trace import here, runner, EAIExecutor, fingerprint, advance

expected = next(row["trace"] for row in map(json.loads,(here/"before.jsonl").open()) if row.get("task_id")=="31_1")
original_loader = runner.load_eai_dataset

def loader(*args, **kwargs):
    rows = original_loader(*args, **kwargs)
    return [row for row in rows if row["task_id"]=="31_1"]

def record(self,state,name,args,**kw):
    result = advance(self,state,name,args,**kw)
    if name=="putobjback" and args[0]=="sponge_1002":
        after = result[0]
        print("before operation",state.holdings, "after", after.holdings, fingerprint(after))
        print("new facts",after.facts.positive-state.facts.positive, "lost",state.facts.positive-after.facts.positive)
        print("matches pre-change input",fingerprint(state)==expected[-2][-1])
        print("matches old output",fingerprint(after)==expected[-1][-1])
        for _,obj in state.holdings:
            if obj:
                old = replace(after, facts=replace(after.facts,positive=after.facts.positive|{("released",obj)}))
                print("restoring release of",obj,"matches old output",fingerprint(old)==expected[-1][-1])
    return result

runner.load_eai_dataset = loader
EAIExecutor.advance = record
runner.main()
