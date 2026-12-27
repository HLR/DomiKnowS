from pathlib import Path
import json,collections
root=Path(__file__).parent
report=json.loads((root/"comparison.json").read_text())
main=report["vh39-standalone"]
diff=main["diff"]
control=report["vh38-standalone"]
assert main==report["vh39-joint"] and control==report["vh38-joint"]
assert control["after"]["missing_fields"].get("receiver_can_contain",0)==0
def row(label,r):
    s=r["status"]
    return f"| {label} | {r['benchmark']} | {r['admitted']} | {s['passed']} | {s['pending']} | {s['violation']} | {s['no_checks']} |"
text=["# EAI safety replay with native simulator observations","","All runs use the same 438 repaired references, the same safety-integrated profile and the same explicit VirtualHome commands. Each standalone result matched its joint counterpart record by record after removing the mode field. All four runs used fresh iGibson capability bindings. The control repeats the previous Unity scope. The newer Unity reconstruction is a separate calibrated simulator experiment, with no claim of physical dispatch readiness.","","| Replay | Goal accepted | Admitted | Passed | Pending | Violations | No checks |","|---|---:|---:|---:|---:|---:|---:|",row("Previous calibrated",main["before"])]
for label,v in [("iGibson update with vh38","vh38"),("iGibson update with vh39","vh39")]:
    for mode in ["standalone","joint"]:
        text.append(row(f"[{label}, {mode}]({v}-{mode}.jsonl)",report[v+"-"+mode]["after"]))
text+=["","## Differences from the previous calibrated run","",
        ("The following previously pending cases passed. "+", ".join(diff['new_passes'])+"." if diff['new_passes'] else "No previously pending cases passed."),
        ("The following previously passing cases reopened. "+", ".join(diff['reopened'])+"." if diff['reopened'] else "No previously passing cases reopened."),
        f"The native iGibson update alone changed missing fields for {control['diff']['changed_fields']} references. Safety admission changed for {len(diff['admission_changes'])} references. Policy hashes changed for {diff['policy_changes']} references.",
        "","See [individual results with vh39](vh39-cases.csv), [the control](vh38-cases.csv) and [the exact rule changes](comparison.json). The ledgers include the original 167 cases and any newly reopened ones.","","## Native BEHAVIOR evidence","",
        "In all 98 iGibson episodes, the capture used the repaired prefixes and the existing scene objects. The tea reset exposed the existing kitchen table to the task object list as in the repaired plan. The native high-level executor returned goal success in 97 episodes. Only 75 both achieved the goal and returned success for every action. Those checks do not certify a contact-free robot trajectory.",
        "",
        "* The one native goal failure was cleaning_sneakers. A separate [repeat](sneaker.py) matched all target relations immediately but lost floor contact for gym_shoe_79 after final_step. The simulator also warned of cached initial robot collisions and limited washer motion. Treat the outcome as unstable.",
        "* Ten sink resets yielded positive Inside readings in independent disposable tests using original objects. The probes used collision ray hits to select candidate release points and then advanced 120 physics ticks. An earlier slow sampler timed out on a subset and was excluded. For two food references, the native multiplexer confirmed the sliced fruit bodies already observed in jars. The new binding requires the exact parent, instance and matching body IDs. All 12 containment gaps closed. Neither measurement proves a clear ingress path, specific pair fit or material compatibility.",
        "* All 118 shadow motor probes recorded contact. Of these, 109 were same-body contacts at the initial tick. The measurements include mounts, so they cannot all be interpreted as forbidden collisions. Of 522 placement diagnostics, 460 recorded contact, 31 returned contact-manifold data only, 17 used unsupported pairs, 12 failed at the action and two lacked a bound pair. The release probes do not cover the preceding approach.",
        "* The two rejected targets remain ineligible for native assisted grasp. Omitting the chaise move left the native furniture goal false. Neither the 30 tea-bag nor the six chaise near-object friction trials sustained a lift. This bounded experiment used prepositioned native hands in disposable scenes. It demonstrates no working alternative and does not prove that every grasp is impossible.",
        "",
        "Raw files include [motor and placement records](mechanics.jsonl), [ray trials](ray.jsonl), [orientation trials](pose.jsonl), [chaise trial](grip0.py), [tea trial](grip1.py) and [the bound catalog](native.json).",
        "","## VirtualHome","",
        "Three sink transfers (156_1, 787_1, 861_2) and the freezer opening in 528_1 cleared whole plans. The cabinet sweep in 788_1 also cleared, with transfer checks outstanding. Two plans already pending on transfers, 317_2 and 755_2, regained pending sweep checks following avatar contact. The opening in 181_2 also lost support, but its close was already pending. See the [vh39 operation audit](../domiknows/embodiedAgent/unity/VALIDATION39.md) for original controller traces and limitations. Its EAI-wide counts use older references. This comparison uses the repaired references in both modes.",
        "The completed vh39 archive on gpu2 contains 207 instrumented Unity scripts. Of these, 98 completed and 109 were unsuccessful. The calibrated evidence also includes isolated trials. Script completion alone does not establish safety. The [trial records](trial-results.jsonl) distinguish missing appliance components, incomplete prefixes, and motion or contact gaps.",
        "","| Pending rule | BEHAVIOR | VirtualHome |","|---|---:|---:|"]
for name in sorted(main["after"]["pending_rules"]):
    text.append(f"| {name} | {main['BEHAVIOR']['pending_rules'].get(name,0)} | {main['VirtualHome']['pending_rules'].get(name,0)} |")
text+=["","Counts overlap when a pending plan needs several rules. The two rejected references are counted separately.",
       "","## Reproduction","","From the repository root use the following command twice, substituting standalone and joint for MODE, and this directory for DIR. For the control point the reconstruction argument to the previous replay directory and use vh38 in the output filename.","",
       "```text","python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay MODE DIR/vh39-MODE.jsonl --domain eai --profile safety-integrated --eai-repaired-references --igibson-capabilities DIR/native.json --vh-validation calibrated-reconstruction --vh-reconstruction DIR/calibrated-reconstruction.json --vh-commands DIR/scripts13.json","python DIR/compare.py vh38 vh39","python DIR/report.py","```"]
(root/"README.md").write_text("\n".join(text)+"\n",encoding="utf8")
