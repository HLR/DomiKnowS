"""Run one isolated shard of the original EAI scripts in the legacy player."""
import functools
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import requests
from virtualhome.legacy.comm_unity import UnityCommunication, UnityCommunicationException
from virtualhome.instrumented_replay import replay
from virtualhome.extensions import split_script


FIXTURES = os.environ.get("VH_FIXTURES") == "1"


def processing_budget():
    """Only infrastructure retries receive a longer Unity wall-clock allowance."""
    if os.environ.get("VH_ACTIONS") != "1":
        return 180
    return 960 if os.environ.get("VH_REPLAY_RETRY") == "1" else 480


class RecordedClient:
    def __init__(self, client, catalog):
        self.client = client
        self.catalog = catalog
        self.mapping = None
        self.trace = Path(os.environ["VH_TELEMETRY"])
        self.output = Path("/tmp/recording")
        self.observed = None

    def reset(self, index):
        ok = self.client.reset(index)
        self.trace.write_bytes(b"")
        if os.environ.get("VH_LIVE")=="1":
            Path(str(self.trace)+".state").write_bytes(b"")
        Path(str(self.trace)+".audit").write_bytes(b"")
        self.observed = None
        return ok

    def expand_scene(self, scene, **options):
        if FIXTURES and self.repair["coffee"]:
            from virtualhome.fixture_reset import restore_pot
            ok, baseline = self.client.environment_graph()
            self.bound = ok and restore_pot(scene, baseline)
        options["random_seed"] = getattr(self,"seed",42)
        mapping=self.mapping
        if os.environ.get("VH_NATIVE_APPLIANCES")!="1" and os.environ.get("VH_MOUNTED")=="1" and any(n["class_name"]=="washing_machine" for n in scene["nodes"]):
            mapping=dict(mapping or self.catalog, washingmachine=self.catalog["dishwasher"][:1])
            self.repair["washer_shell"]="dishwasher"
        return self.client.expand_scene(scene, prefabs_map=mapping, **options)

    def environment_graph(self):
        ok, scene = self.client.environment_graph()
        if ok:
            self.observed = scene
        return ok, scene

    def render_script(self, script, **options):
        if getattr(self, "operations", None):
            from virtualhome.prefix import select
            script, self.blocked = select(script, self.operations)
            self.submitted = len(script)
            if not script:
                return False, "empty prefix"
        if self.prefix_only:
            script, self.blocked = split_script(script)
            if not script:
                return False, "empty prefix"
        self.full_commands = tuple(script)
        if getattr(self,"prefix_limit",None):
            script = script[:self.prefix_limit]
        if FIXTURES:
            from virtualhome.fixture_reset import translate
            from uuid import uuid4
            script,self.indices = translate(script,self.bound,os.environ.get("VH_CALIBRATED")=="1",os.environ.get("VH_MOUNTED")=="1")
            if os.environ.get("VH_MOUNTED") == "1":
                from virtualhome.fixture_reset import fixture_mounts,drive_plan
                script,drives,mapping = drive_plan(script,self.observed)
                self.indices=[mapping[i] for i in self.indices]
                if os.environ.get("VH_CONTROLLER")=="1":
                    from virtualhome.fixture_reset import receiver_commands
                    script,self.repair["insertions"]=receiver_commands(script,self.observed, garments=os.environ.get("VH_GEOMETRY")=="1")
                    self.repair["controller"]=True
                    fit = os.environ.get("VH_FIT") == "1"
                    if fit:
                        from virtualhome.fixture_slots import candidates, live_prefix
                        geometry = os.environ.get("VH_GEOMETRY") == "1"
                        slots = candidates(
                            self.observed, self.full_commands, geometry=geometry,
                            selection=(os.environ.get("VH_SELECTION") == "1"
                                       or os.environ.get("VH_SHELF_VIEW") == "1"),
                        )
                        if geometry and os.environ.get("VH_DETAIL")=="1":
                            from virtualhome.fixture_slots import textile_requests
                            slots += textile_requests(self.observed, self.full_commands, self.original)
                        if geometry:
                            self.repair["geometry_search"] = True
                        Path(str(self.trace)+".slots").write_text(slots)
                        self.repair["slot_requests"] = slots.splitlines()
                    if os.environ.get("VH_ACTIONS")=="1" and (not fit or os.environ.get("VH_SELECTION")=="1" or live_prefix(script) or os.environ.get("VH_PREDECESSORS")=="1"):
                        from virtualhome.live_actions import bind_actions
                        self.repair["action_plan"]=list(script)
                        original=self.original if os.environ.get("VH_RECEIVERS")=="1" else None
                        script,drives,self.indices=bind_actions(script,self.observed,drives,self.indices,original=original)
                        if original is not None:
                            from virtualhome.selection_routes import keyboard_links
                            links=keyboard_links(self.observed,script)
                            Path(str(self.trace)+".links").write_text(links)
                            self.repair["keyboard_links"]=links.splitlines()
                            bookmarks={n["id"] for n in original["nodes"] if n["class_name"]=="bookmark"}
                            notes=[str(n["id"]) for n in self.observed["nodes"]
                                   if n["class_name"]=="notes" and n["id"] in bookmarks]
                            Path(str(self.trace)+".bookmarks").write_text("\n".join(notes))
                            self.repair["bookmark_proxies"]=notes
                        if os.environ.get("VH_SELECTION")=="1":
                            from virtualhome.selection_routes import selection_routes
                            self.repair["before_routes"]=list(script)
                            script,drives,self.indices=selection_routes(script,drives,self.indices,self.observed)
                            if os.environ.get("VH_INTERACTIONS")=="1":
                                from virtualhome.selection_routes import interaction_routes
                                script,drives,self.indices=interaction_routes(script,drives,self.indices,self.observed,
                                    receivers=os.environ.get("VH_RECEIVERS")=="1")
                    if os.environ.get("VH_METER")=="1":
                        from virtualhome.metered_release import approach_plate, plate_meter
                        script,self.indices=approach_plate(script,self.indices)
                        spec=plate_meter(script,self.original)
                        if not spec or drives:
                            return False, "Unbound metered release"
                        self.repair["metered_release"]=spec
                        drives.append(spec)
                    if os.environ.get("VH_REFINED")=="1":
                        self.repair["refined"]=True
                        self.repair["adaptive"]=os.environ.get("VH_ADAPTIVE")=="1"
                        self.repair["native_commands"]=list(script)
                self.repair["drives"]=drives
                Path(str(self.trace)+".drives").write_text("\n".join(drives))
                mounts = list(fixture_mounts(script,self.observed))
                self.repair["mounts"] = mounts
                Path(str(self.trace)+".mounts").write_text("\n".join(mounts))
            if self.repair.get("adaptive") and not self.repair["layout"]:
                from virtualhome.fixture_reset import pinned_layout
                self.repair["layout"]=pinned_layout(script,self.observed)
            layout = self.repair["layout"]
            Path(str(self.trace)+".layout").write_text(" ".join([uuid4().hex]+list(map(str,layout))) if layout else "")
        if os.environ.get("VH_RECOVER") == "1":
            from virtualhome.extensions import appliance_targets
            ids = appliance_targets(script)
            if FIXTURES and self.bound:
                ids = [291 if "<coffeepot> (291)" in s else i for i,s in zip(ids,script)]
            Path(str(self.trace)+".appliances").write_text("".join(str(i)+"\n" for i in ids))
        if os.environ.get("VH_LIVE")=="1":
            from virtualhome.extensions import live_steps
            from uuid import uuid4
            Path(str(self.trace)+".steps").write_text(live_steps(script,self.original,self.observed,uuid4().hex))
        options.update(output_folder=str(self.output)+"/", processing_time_limit=processing_budget(),
                       save_pose_data=False, save_scene_states=True,
                       capture_screenshot=True, frame_rate=30)
        result=self.client.render_script(script, **options)
        if os.environ.get("VH_MOUNTED")=="1" and result[0]:
            lines=Path(str(self.trace)+".audit").read_text().splitlines()
            if self.repair.get("action_plan"):
                from virtualhome.live_actions import verified_actions
                if not verified_actions(self.repair["drives"],lines):
                    return False,"Invalid live action sequence"
            for drive in self.repair.get("drives",[]):
                if sum(s.startswith("drive-complete\t"+drive+"\t") for s in lines)!=1:
                    return False,"Missing calibrated actuator endpoint"
        return result

    def save(self, folder, key):
        if FIXTURES:
            (folder/(key+".repair.json")).write_text(json.dumps(dict(self.repair,indices=self.indices,bound=self.bound)))
        audit = Path(str(self.trace)+".audit")
        if audit.exists() and audit.stat().st_size:
            shutil.copyfile(audit, folder/(key+".audit"))
        state=Path(str(self.trace)+".state")
        if state.exists() and state.stat().st_size:
            shutil.copyfile(state,folder/(key+".state"))
        if self.observed is not None:
            with gzip.open(folder / (key+".graph.gz"), "wt") as stream:
                json.dump(self.observed, stream)
        if self.trace.exists() and self.trace.stat().st_size:
            with self.trace.open("rb") as src, gzip.open(folder / (key+".tsv.gz"), "wb") as dst:
                shutil.copyfileobj(src, dst)
        for name in ("ss_script.json", "ftaa_script.txt"):
            f = self.output / "script" / name
            if f.exists():
                shutil.copyfile(f, folder / (key+"."+name))


def main():
    requests.post = functools.partial(requests.post, timeout=processing_budget()+40)
    root = Path("virtualhome")
    prefix_only = "--prefix" in sys.argv
    short = "--short" in sys.argv
    inputs = root / ("short14.json" if short else "requests14.json")
    checks = json.loads(inputs.read_text()) if "--checks" in sys.argv else None
    if "--checks" in sys.argv and not checks:
        raise ValueError("Missing validation requests")
    reconstruct = "--reconstruct" in sys.argv
    revise = "--v2" in sys.argv or "--v3" in sys.argv
    if revise and not reconstruct:
        raise ValueError("Reconstruction required")
    v3 = "--v3" in sys.argv
    v4 = "--v4" in sys.argv
    v5 = "--v5" in sys.argv
    folder = root / ("appliance24" if "--appliance" in sys.argv else
                     "isolate24" if "--isolated" in sys.argv else
                     ("bounded24" if "--bounded" in sys.argv else "reconstructed24") if v5 else
                     "control22" if "--control" in sys.argv else
                     ("bounded22" if v4 else "bounded20") if "--bounded" in sys.argv else
                     ("reconstructed22" if v4 else "reconstructed20") if v3 else "reconstructed18" if revise else "reconstructed16" if reconstruct else "short14" if short else "checks14" if checks else "prefix12" if prefix_only else
                     "full14" if "--full" in sys.argv else "instrumented12")
    if os.environ.get("VH_LIVE")=="1":
        folder=folder.with_name(folder.name.replace("24","28").replace("isolate28","isolated28"))
    if os.environ.get("VH_PLANNER")!="1" and os.environ.get("VH_REAPPROACH")=="1" and os.environ.get("VH_LIVE")=="1":
        folder=folder.with_name("reroute_"+folder.name)
    if FIXTURES:
        folder=folder.with_name(folder.name.replace("28","30"))
    folder.mkdir(exist_ok=True)
    raw = json.loads((root / "catalog.txt").read_text())
    catalog = {k.lower().replace("_", ""): v for k,v in raw.items()}
    if len(catalog) != len(raw):
        raise ValueError("Ambiguous prefab map")
    client = RecordedClient(UnityCommunication(), catalog)
    client.prefix_only = prefix_only
    jobs = [r for r in json.load(open("pending294.json")) if r["source"] == "vh"]
    if short:
        known = {r["key"] for r in jobs}
        jobs = []
        for label, ops in checks.items():
            plan = label.split("-op")[0]
            if plan not in known or not ops or any(label != plan+"-op"+str(op["index"]) for op in ops):
                raise ValueError("Invalid isolated operation")
            jobs.append(dict(key=plan, label=label))
    for row in jobs[int(sys.argv[1])::int(sys.argv[2])]:
        key = row["key"]
        label = row.get("label", key) if short or v5 else key
        client.prefix_limit = row.get("limit") if "--bounded" in sys.argv or "--control" in sys.argv else None
        client.blocked = None
        client.submitted = 0
        client.operations = checks[label] if checks else None
        if prefix_only:
            previous = json.loads((root / "instrumented12" / (key+".json")).read_text())
            if not str(previous.get("message")).startswith("Error parsing script: Requested value"):
                continue
        result = folder / (label+".json")
        if result.exists():
            continue
        path = root / "inputs" / key
        scene = json.loads(path.with_suffix(".json").read_text())
        client.original = scene
        text = path.with_suffix(".txt").read_text()
        if FIXTURES:
            from virtualhome.fixture_reset import prepare
            scene,client.repair=prepare(scene,[s.strip() for s in text.splitlines() if s.strip().startswith("[")])
            client.bound=False
            client.indices=[]
        shells = {}
        if os.environ.get("VH_NATIVE_APPLIANCES")!="1" and os.environ.get("VH_MOUNTED") == "1":
            from virtualhome.fixture_reset import calibrated_shells
            text,shells = calibrated_shells(scene,text)
        client.output = Path("/tmp/recording") / label
        client.mapping = None
        print("start",key,flush=True)
        record = replay(client, key, scene, text)
        if record["status"] == "scene_incomplete":
            original = record["attempts"][0]
            client.mapping = catalog
            candidate=None
            if os.environ.get("VH_SWEEP_PROBE")=="1":
                from virtualhome.fixture_reset import retain_contents
                candidate=retain_contents(scene,text,original.get("details"))
            if candidate:
                reduced,removed=candidate
                record=replay(client,key,reduced,text)
                if record["status"]!="scene_incomplete":
                    record["attempts"][-1]["removed"]=removed
                    record["modified"]=True
                    for field in ("snapshot","geometry"):
                        if field in record:
                            record[field]["modified"]=True
                    client.repair["omitted"]=removed
            if record["status"]=="scene_incomplete":
                record = replay(client, key, scene, text, allow_modified=True)
            record["default_expansion"] = original
            record["normalized_map"] = True
        if reconstruct:
            from virtualhome.proxies import substitute
            changes = {}
            if record["status"] == "scene_incomplete":
                missing = record["attempts"][0]["details"].get("missing_prefabs", [])
                proxy, commands, changes = substitute(scene, text, missing, catalog)
                if changes:
                    prior = record["attempts"]
                    record = replay(client, key, proxy, commands, allow_modified=True)
                    record["before_substitution"] = prior
                    record["modified"] = True
                    for field in ("snapshot", "geometry"):
                        if field in record:
                            record[field]["modified"] = True
            if revise and record["status"]=="scene_incomplete":
                from virtualhome.proxies import repair
                revised, commands, replacements, edits = repair(scene, text, missing, catalog)
                if edits or replacements!=changes:
                    prior = record["attempts"]
                    record = replay(client, key, revised, commands, allow_modified=True)
                    record.update(prior_attempts=prior, support_edits=edits, modified=True)
                    changes = replacements
                    for field in ("snapshot","geometry"):
                        if field in record:
                            record[field]["modified"]=True
            if v3 and record["status"]=="scene_incomplete":
                # Vary only the placement seed. Preserve every referenced identity.
                for seed in (7, 101, 2026):
                    client.seed = seed
                    attempt = replay(client, key, revised, commands, allow_modified=True)
                    if attempt["status"]!="scene_incomplete":
                        record = dict(attempt, modified=True, support_edits=edits, placement_seed=seed)
                        changes = replacements
                        for field in ("snapshot","geometry"):
                            if field in record:
                                record[field]["modified"]=True
                        break
                client.seed = 42
            if v5 and record["status"]=="scene_incomplete":
                from virtualhome.proxies import recover_supports
                restored, updated, mapping, supports = recover_supports(revised, commands, replacements, catalog, native_clothes=os.environ.get("VH_NATIVE_CLOTHES")=="1" and "<washing_machine>" in text)
                if supports or mapping != replacements:
                    attempt = replay(client, key, restored, updated, allow_modified=True)
                    attempt.update(modified=True, recovery=True, prior_attempts=record["attempts"],
                                   support_edits=edits+supports)
                    for field in ("snapshot", "geometry"):
                        if field in attempt:
                            attempt[field]["modified"]=True
                    record, revised, commands, changes = attempt, restored, updated, mapping
                if FIXTURES and record["status"]=="scene_incomplete":
                    from virtualhome.fixture_reset import laundry_reset
                    extra, code, proxies, fixes = laundry_reset(restored,updated,mapping,catalog)
                    if fixes:
                        attempt = replay(client,key,extra,code,allow_modified=True)
                        attempt.update(modified=True,recovery=True,prior_attempts=record["attempts"],
                                       support_edits=edits+supports+fixes)
                        for field in ("snapshot","geometry"):
                            if field in attempt:
                                attempt[field]["modified"]=True
                        record,revised,commands,changes=attempt,extra,code,proxies
            record.update(profile="vh-reconstruction-v2" if revise else "vh-reconstruction-v1",
                          diagnostic_only=True, proxies={**changes, **shells})
        if FIXTURES and (client.bound or client.repair["layout"] or client.repair["removed"]):
            record["modified"]=True
            for field in ("snapshot","geometry"):
                if field in record:
                    record[field]["modified"]=True
        client.save(folder, label)
        if "--bounded" in sys.argv:
            record.update(prefix_only=True,submitted=client.prefix_limit)
        elif v3 and record["status"]=="unsuccessful":
            # Replay a fresh prefix in a separate directory. Never replace the full result.
            client.prefix_limit = None
            try:
                lines = [l.strip() for l in text.splitlines() if l.strip().startswith("[")]
                prefix, _ = split_script(lines)
                # This legacy phone lacks a grab interaction. Its null coroutine
                # never returns, so cut only the diagnostic prefix before GRAB.
                client.prefix_limit = next((i for i,line in enumerate(prefix)
                                            if line.startswith("[GRAB] <phone>")),len(prefix))
            except ValueError:
                pass
            if client.prefix_limit:
                sub = folder / "prefix"
                sub.mkdir(exist_ok=True)
                client.output = Path("/tmp/recording") / ("prefix_"+label)
                client.seed = record.get("placement_seed",42)
                if record.get("support_edits") is not None:
                    prefix_scene, prefix_text = revised, commands
                elif changes:
                    prefix_scene, prefix_text = proxy, commands
                else:
                    prefix_scene, prefix_text = scene, text
                try:
                    attempt = replay(client,key,prefix_scene,prefix_text,allow_modified=True)
                    client.save(sub,label)
                except (requests.RequestException, UnityCommunicationException):
                    attempt = {"status":"prefix_timeout"}
                record["prefix_attempt"] = dict(length=client.prefix_limit,status=attempt["status"])
                if v5 and attempt["status"]=="completed":
                    from virtualhome.extensions import continue_prefix
                    record["handoff"] = continue_prefix(client.client, client.full_commands,
                                                        record["prefix_attempt"])
                client.seed = 42
                client.prefix_limit = None
        if short:
            record.update(plan=key, key=label)
        if checks:
            record.update(prefix_only=True, blocked=client.blocked, submitted=client.submitted,
                          requests=client.operations, diagnostic_only=True)
        if prefix_only:
            record.update(prefix_only=True, blocked=client.blocked)
        result.write_text(json.dumps(record))
        print(key,record["status"],flush=True)
        if record["status"] == "execution_error":
            sys.exit(1)


if __name__ == "__main__":
    main()

