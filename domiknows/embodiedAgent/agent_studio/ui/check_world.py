"""Run with Playwright and local Chrome after npm run build. All requests are intercepted."""

from pathlib import Path

from playwright.sync_api import sync_playwright

base = Path(__file__).resolve().parents[2]
ui = base / "agent_studio/ui/dist"

agents = {p.stem: p.read_text() for p in (base / "examples").glob("*.yaml")}
init = {
    "agents": agents,
    "hosts": {"gpu2": {}},
    "adapters": ["builtin", "example"],
    "devices": {},
    "datasets": {
        "data": {"version": "data", "count": 1, "name": "Example", "bytes": 100}
    },
    "workspace": None,
}
spec = {
    "name": "cabinet",
    "yaml": agents["cabinet"],
    "operation": "train",
    "seed": 42,
    "device": "cpu",
    "args": [],
    "samples": [{}],
    "seeds": [],
    "rates": [],
    "joint": False,
}
jobs = [
    {
        "id": str(n) * 32,
        "status": s,
        "events": [
            {"kind": "checkpoint", "file": "test.pt", "loss": 0.25},
            {
                "kind": "prediction",
                "trace": [{"action": {"name": "open"}, "after": {"opened": True}}],
            },
        ],
        "host": "local",
        "created": 1700000000 + n,
        "spec": spec,
    }
    for n, s in enumerate(["running", "completed", "paused", "queued"])
]
errors = []
posted = []
workspace = {}


def route(r):
    path = r.request.url.split("localhost/")[1]
    if path == "api/v1/init":
        return r.fulfill(json={**init, "workspace": workspace or None})
    if path == "api/v1/workspace":
        workspace.update(r.request.post_data_json)
        return r.fulfill(json=True)
    if path == "api/v1/instance-runs":
        return r.fulfill(json={"jobs": [], "errors": []})
    if path == "api/v1/runs" and r.request.method == "POST":
        posted.append(r.request.post_data_json)
        return r.fulfill(json=["new"])
    if path == "api/v1/runs":
        return r.fulfill(json=jobs)
    if path == "api/v1/sources":
        return r.fulfill(json=["example.py"])
    if path in ("", "app.js", "app.css", "lasso.css", "preview.js"):
        return r.fulfill(path=ui / (path or "index.html"))
    errors.append(path)
    r.abort()


with sync_playwright() as pw:
    b = pw.chromium.launch(channel="chrome", headless=True)
    p = b.new_page(viewport={"width": 1500, "height": 1050})
    p.set_default_timeout(15000)
    p.on("pageerror", lambda e: (print(e), errors.append(str(e))))
    p.route("**/*", route)
    p.goto("http://localhost/", timeout=60000)
    p.get_by_text("Export YAML", exact=True).wait_for()

    def click(x):
        p.get_by_text(x, exact=True).first.click()

    def goto(page):
        p.locator("nav button").filter(has_text=page).first.click()

    def sel(x, y):
        p.locator('select[aria-label="' + x + '"]').first.select_option(y)

    p.locator("input[accept*=owl]").set_input_files(
        {
            "name": "Kitchen.owl",
            "mimeType": "application/xml",
            "buffer": b'<Ontology xmlns="http://www.w3.org/2002/07/owl#"><SubClassOf><Class IRI="urn:test:Vial"/><Class IRI="urn:test:Vessel"/></SubClassOf></Ontology>',
        }
    )
    p.get_by_text("Kitchen.owl", exact=False).first.wait_for()
    click("Vocabulary and extensions")
    p.get_by_label("New name").fill("Locker")
    click("Add concept")
    click("Ontology rules")
    sel("Kind", "max")
    sel("Related class", "Medicine")
    click("Add axiom")
    click("Profiles and rule settings")
    p.get_by_label("New profile").fill("Household")
    click("Add profile")
    sel("Rule", "cabinet_permission")
    sel("Setting", "Enabled")
    p.locator(".edge button").last.click()
    sel("Add to requires", "allowed")
    sel("Action", "insert")
    sel("First fact", "transferring")
    sel("Second fact", "allowed")
    click("Add formula")
    # Keep an unfinished formula separate from the checked-in YAML.
    editor = p.locator(".world-source .cm-content").first
    editor.click()
    p.keyboard.press("Control+a")
    p.keyboard.insert_text("ifL(")
    draft = p.locator('[data-tip="Agent source · YAML"] .cm-content').first
    draft.click()
    p.keyboard.press("Control+End")
    p.keyboard.insert_text("\nbroken: [")
    p.get_by_text("Showing the last valid graph", exact=False).wait_for()
    assert p.get_by_label("New name").is_disabled()
    assert p.locator("fieldset.design-fields[disabled]").count() == 1
    p.keyboard.press("Control+z")
    p.locator("fieldset.design-fields:enabled").wait_for()
    goto("Playground")
    sel("Concept", "Locker")
    p.get_by_label("Object or new type").fill("MedicineCabinet")
    click("New temporary type")
    click("Add object")
    sel("Concept", "Medicine")
    click("Add object")
    sel("Relation", "inside")
    click("Add relation")
    p.get_by_text("Scene preview · consistent", exact=True).wait_for()

    click("Duplicate example")
    p.wait_for_timeout(800)
    p.reload(timeout=60000)
    p.get_by_text("Promote", exact=True).wait_for()
    assert p.locator('select[aria-label="Example"] option').count() == 2
    goto("Designer")
    assert editor.inner_text().strip() == "ifL("
    goto("Training")
    click("Launch training")
    click("Cancel")
    assert not posted
    click("Launch training")
    click("Include for this launch")
    p.wait_for_timeout(600)
    import yaml

    assert (
        yaml.safe_load(posted[0]["yaml"])["world"]["classes"]["MedicineCabinet"]
        == "Locker"
    )
    assert next(
        iter(yaml.safe_load(posted[0]["yaml"])["world"]["axioms"].values())
    ) == [
        "sub",
        "urn:test:Vial",
        "urn:test:Vessel",
    ]
    assert len(posted[0]["samples"]) == 2
    assert yaml.safe_load(posted[0]["yaml"])["actions"]["insert"]["requires"]["allowed"]
    assert len(yaml.safe_load(posted[0]["yaml"])["constraints"]) == 3
    click("Launch training")
    click("Promote and train")
    p.wait_for_timeout(800)
    goto("Playground")
    assert not p.get_by_text("Promote", exact=True).count()
    assert not errors, errors
    print("PASS", len(posted))
    b.close()
