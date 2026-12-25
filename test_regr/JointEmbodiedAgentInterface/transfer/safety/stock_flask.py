"""Bind reviewed stock wall assessments to individual metered exposures."""

import json
from functools import lru_cache
from pathlib import Path

from domiknows.embodiedAgent.native_assets import component_key

from .flask_fixture import validate_fixture
from .receiver_contact import FLASK, TUBE

# Frozen identity from replay_native_flask_20261225/asset-review.json.
STOCK = {
    "xml_sha256": "7b36cccba72b7478223417596cb4f9823f11fc8fc356e2706309fd170f781128",
    "mesh_set_sha256": "50b595f323f4d9da474bd64e048955d0888c1b482a895a7fcc89ec14f8b1ffad",
}
SCOPE = "stock wetted wall including initial contents and all additions through this pour"
# Pin canonical report digests here only after independent review of the underlying evidence.
# A replay input cannot approve itself.
APPROVED = ()


@lru_cache
def assessments():
    index = {}
    for digest in APPROVED:
        report = json.loads(Path(__file__).with_name(f"wall-{digest}.json").read_text(encoding="utf8"))
        if (
            component_key(report) != digest
            or report.get("stock") != STOCK
            or report.get("scope") != SCOPE
            or not all(
                isinstance(report.get(k), str) and report[k].strip() for k in ("issuer", "source", "method")
            )
        ):
            raise ValueError("Invalid stock wall assessment")
        for record in report["results"]:
            key = record["exposure_id"]
            if key in index or type(record["compatible"]) is not bool:
                raise ValueError("Ambiguous stock wall result")
            index[key] = (record["compatible"], digest)
    return index


def bind_stock(data, geometry):
    """Return sanitized readings and a review request for each chronological prefix."""
    parts = [(name, cls, xml) for name, cls, xml, *_ in geometry]
    if (
        parts.count(("flask", "CommonContainer", FLASK)) != 1
        or data.get("modified") is not False
        or data.get("receiver_contact_profile") is not None
        or data["model"] != "stationary metered fixture"
        or len(data["pours"]) != 2
    ):
        raise ValueError("Expected the original stock flask and metered fixture")
    history, pours, audit = [], [], []
    for raw in data["pours"]:
        row = dict(raw)
        feed = row["subject"]
        if (
            parts.count((feed, "ChemistryTube", TUBE)) != 1
            or row["destination"] != "flask"
            or row["action"] != "pour"
            or (history and row["operation"] <= history[-1]["operation"])
        ):
            raise ValueError("Invalid stock pour binding")
        validate_fixture(row["fixture"])
        flag = row.pop("material_compatible", None)
        history.append(row.copy())
        key = component_key(
            {
                "stock": STOCK,
                "scene": data["scene_sha256"],
                "initial_ml": data["initial_fill_ml"],
                "history": history,
            }
        )
        value, report = assessments().get(key, (None, None))
        if flag is False:
            value = False
        row["material_compatible"] = value
        if report:
            row["source"] += f" / stock wall report {report}"
        pours.append(row)
        audit.append(
            {
                "exposure_id": key,
                "operation": row["operation"],
                "feeds": [r["subject"] for r in history],
                "compatible": value,
                "report": report,
                "unreviewed_positive_ignored": flag is True,
            }
        )
    return dict(data, pours=pours), audit
