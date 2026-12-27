"""Count the combinations exercised by the catalogue tests, by rule."""
from pathlib import Path
import ast
import csv
import re

root = Path(__file__).parent
doc = root.parent / "test_regr/JointEmbodiedAgentInterface/transfer/safety/SAFETY_CONSTRAINTS.md"
blocks = re.findall(r"^```python\n(.*?)\n```", doc.read_text(encoding="utf-8"), re.M | re.S)
assert len(blocks) == 27
with (root/"coverage.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["rule","variables","complete assignments","evidence combinations","mixed binding tests"])
    for block in blocks:
        expression = ast.parse(block,mode="eval").body
        name = next(k.value.value for k in expression.keywords if k.arg=="name")
        predicates = [n for n in ast.walk(expression) if isinstance(n,ast.Call)
                      and ast.unparse(n.func) not in {"ifL","andL","orL","notL"}]
        count = len({ast.unparse(c.func) for c in predicates})
        roles = sorted({a.value for c in predicates for a in c.args})
        writer.writerow([name," ".join(roles),2**count,3 if name=="grounded__preservation" else 3**count,len(roles)])
