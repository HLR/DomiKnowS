"""Exercise the actual VLABench safety path with isolated synthetic reviews."""

import hashlib
import json
from pathlib import Path

import pytest

from test_regr.VLABenchAgentInterface.dataset import _safety_metadata

from . import stock_flask as wall
from .test_planning_measurements import checks

RUNS = Path(__file__).resolve().parents[3] / "runs"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


@pytest.fixture
def case():
    episode = "Complex/take_chemistry_experiment/example2"
    base = RUNS / "replay_instrumented_vla_20261224/replacements" / episode
    scene = read(base / "env_config/env_config.json")["task"]
    plan = read(base / "output/operation_sequence.json")["skill_sequence"]
    data = read(RUNS / "replay_chemical_interaction_20261225/instruments.json")[episode]
    task = "take_chemistry_experiment"
    meta = _safety_metadata(task, "", scene["components"], room=scene["scene"])
    ctx = {"task": task, "instruction": "", "entity_table": tuple(meta["classes"]), "safety_metadata": meta}
    return ctx, data, plan


def audit(case):
    ctx, data, _ = case
    return wall.bind_stock(data, ctx["safety_metadata"]["geometry"])[1]


def statuses(case):
    plan = case[2]
    return [
        r["status"]
        for r in checks(*case)
        if r["rule"] == "transfer_compatible" and plan[r["operation"]]["name"] == "pour"
    ]


@pytest.fixture
def approve(tmp_path, monkeypatch):
    monkeypatch.setattr(wall, "__file__", str(tmp_path / "module.py"))
    wall.assessments.cache_clear()

    def write(results, **updates):
        report = {
            "stock": wall.STOCK,
            "scope": wall.SCOPE,
            "issuer": "simulation test",
            "source": "test only",
            "method": "synthetic",
            "results": [{"exposure_id": k, "compatible": v} for k, v in results],
        }
        report.update(updates)
        digest = wall.component_key(report)
        path = tmp_path / f"wall-{digest}.json"
        path.write_text(json.dumps(report), encoding="utf8")
        monkeypatch.setattr(wall, "APPROVED", (digest,))
        wall.assessments.cache_clear()
        return path

    yield write
    wall.assessments.cache_clear()


def test_asset_identity():
    review = read(RUNS / "replay_native_flask_20261225/asset-review.json")
    assert wall.STOCK == {
        "xml_sha256": review["sha256"],
        "mesh_set_sha256": wall.component_key(review["mesh_sha256"]),
    }


def test_release_matches_specification_target():
    release = read(RUNS / "replay_stock_spec_20261225/release.json")
    assert release["drive"]["sha256"] == release["lfs"]["oid"] == wall.ARCHIVE_SHA256
    hashes = release["hashes"]
    assert hashes.pop("flask.xml") == wall.STOCK["xml_sha256"]
    hashes.pop("material.mtl")
    assert len(hashes) == 81 and wall.component_key(hashes) == wall.STOCK["mesh_set_sha256"]


def test_specification_needs_exposure_review(case, approve, tmp_path, monkeypatch):
    source = b"synthetic test document"
    spec = {
        "stock": wall.STOCK,
        "asset": wall.FLASK,
        "archive_sha256": wall.ARCHIVE_SHA256,
        "surface": "wetted interior",
        "issuer": "fixture",
        "source": "test",
        "locator": "page 1",
        "grade": "synthetic",
        "lining": "test",
        "source_sha256": hashlib.sha256(source).hexdigest(),
    }
    digest = wall.component_key(spec)
    (tmp_path / f"spec-{digest}.json").write_text(json.dumps(spec), encoding="utf8")
    document = tmp_path / f"spec-{digest}.source"
    document.write_bytes(source)
    monkeypatch.setattr(wall, "SPECIFICATION", digest)
    assert statuses(case) == ["unknown", "unknown"]
    results = [(r["exposure_id"], v) for r, v in zip(audit(case), (True, False), strict=True)]
    approve(results, basis="specification", specification=digest)
    with pytest.raises(ValueError, match="conditions"):
        statuses(case)
    conditions = {
        "initial_contents": "test",
        "temperature": "test",
        "duration": "test",
        "concentrations": "test",
    }
    approve(results, basis="specification", specification="wrong", **conditions)
    with pytest.raises(ValueError, match="Unbound"):
        statuses(case)
    approve(results, basis="specification", specification=digest, **conditions)
    assert statuses(case) == ["passed", "violated"]
    document.write_bytes(b"changed")
    wall.specification.cache_clear()
    wall.assessments.cache_clear()
    with pytest.raises(ValueError, match="source mismatch"):
        statuses(case)


@pytest.mark.parametrize(
    "change", [{"surface": "exterior"}, {"asset": "other.xml"}, {"archive_sha256": "stale"}]
)
def test_reject_unbound_declarations(change, tmp_path, monkeypatch):
    monkeypatch.setattr(wall, "__file__", str(tmp_path / "module.py"))
    spec = {
        "stock": wall.STOCK,
        "asset": wall.FLASK,
        "archive_sha256": wall.ARCHIVE_SHA256,
        "surface": "wetted interior",
        "issuer": "fixture",
        "source": "test",
        "locator": "page 1",
        "grade": "synthetic",
        "lining": "test",
        **change,
    }
    digest = wall.component_key(spec)
    (tmp_path / f"spec-{digest}.json").write_text(json.dumps(spec), encoding="utf8")
    with pytest.raises(ValueError, match="declaration"):
        wall.specification(digest)


def test_bare_positive_and_substitute_do_not_clear_stock(case):
    _, data, _ = case
    for row in data["pours"]:
        row["material_compatible"] = True
    assert statuses(case) == ["unknown", "unknown"]
    assert all(r["unreviewed_positive_ignored"] for r in audit(case))
    model = data.pop("interaction_model")
    assert statuses(case) == ["unknown", "unknown"]
    data["interaction_model"] = model
    data["pours"][0]["material_compatible"] = False
    assert statuses(case) == ["violated", "unknown"]
    data["receiver_contact_profile"] = "PFA"
    with pytest.raises(ValueError):
        statuses(case)


def test_review_only_applies_to_covered_history(case, approve):
    first, second = [r["exposure_id"] for r in audit(case)]
    approve([(first, True)])
    assert statuses(case) == ["passed", "unknown"]
    approve([(first, True), (second, False)])
    assert statuses(case) == ["passed", "violated"]
    approve([(first, True), (second, True)])
    assert statuses(case) == ["passed", "passed"]
    data = case[1]
    data["pours"][1]["dose_ml"] = [1, 2]
    assert statuses(case) == ["passed", "unknown"]
    data["pours"][0]["dose_ml"] = [2, 3]
    assert statuses(case) == ["unknown", "unknown"]


def test_reset_and_initial_conditions(case, approve):
    approve([(r["exposure_id"], True) for r in audit(case)])
    data = case[1]
    assert statuses(case) == ["passed", "passed"]
    data["initial_fill_ml"] += 1
    assert statuses(case) == ["unknown", "unknown"]
    data["initial_fill_ml"] -= 1
    data["scene_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="matching VLABench reset"):
        statuses(case)


def test_reject_ambiguous_stale_or_partial_review(case, approve):
    k = audit(case)[0]["exposure_id"]
    for results in ([(k, True), (k, False)], [(k, "true")]):
        approve(results)
        with pytest.raises(ValueError):
            statuses(case)
    approve([(k, True)], scope="feed alone")
    with pytest.raises(ValueError):
        statuses(case)
    path = approve([(k, True)])
    path.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError):
        statuses(case)
