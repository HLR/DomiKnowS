"""Measured moving components for the calibrated reconstruction only."""

import re

import numpy as np


def token(text):
    return re.sub("[^a-z]", "", text.lower())


def applicability(node, command):
    """Classify missing physical affordances without waiving a benchmark rule."""
    if not node:
        return "missing fixture"
    name = token(node["class_name"])
    if name == "mail":
        return "mail needs a verified physical or application action binding"
    if name in {"desk", "nightstand"} and "CAN_OPEN" not in node.get("properties", ()):
        return "no articulated drawer in the source graph"
    if name in {"coffemaker", "coffeemaker"} and "<coffe_maker>" in command:
        return "requires reservoir lid geometry"
    return None


def measure(row, reset, data, motion):
    owner = row["subject"].rsplit("_", 1)[1]
    fixture = row["subject"].rsplit("_", 1)[0]
    nodes = [n for n in reset["nodes"] if str(n["id"]) == owner]
    if (
        len(nodes) != 1
        or token(nodes[0]["class_name"]) != token(fixture)
        or "CAN_OPEN" not in nodes[0].get("properties", ())
    ):
        raise ValueError("Unbound articulated receiver")
    parts, shapes, samples = data
    marker = motion["index"], motion["marker"]
    moving = {track["part"] for track in motion["tracks"]}
    housing = []
    slides = []
    for j, part in parts.items():
        if part[0] != owner or part[4] != "False" or shapes[j][4] == "empty":
            continue
        seq = samples.get(j, [])
        before = [v for v in seq if v[1] == marker]
        if j not in moving:
            if seq and all(v[2] == "pose" and v[3] == seq[0][3] for v in seq):
                housing.append(j)
            continue
        label = token(part[2] + " " + shapes[j][1])
        if not (
            ("reservoirlid" in label) if fixture == "coffe_maker"
            else ("envelopeflap" in label or "mailflap" in label) if fixture == "mail"
            else ("drawer" in label)
        ):
            raise ValueError("Moving collider is not the requested component")
        if len(before) < 2 or any(v[2] != "pose" for v in before):
            raise ValueError("Incomplete moving component")
        if fixture not in ("coffe_maker", "mail"):
            initial = [v for v in seq if v[0] < before[0][0]]
            if not initial or initial[-1][2] != "pose":
                raise ValueError("Missing initial drawer pose")
            poses = np.array([initial[-1][3]] + [v[3] for v in before])
            if not np.isfinite(poses).all() or not np.allclose(
                poses[:, 3:], poses[0, 3:], atol=1e-5, rtol=0
            ):
                raise ValueError("Unstable drawer orientation or scale")
            delta = poses[:, :3] - poses[0, :3]
            travel = np.linalg.norm(delta[-1])
            if not 0.02 <= travel <= 1.2:
                raise ValueError("Unverified drawer stroke")
            axis = delta[-1] / travel
            u = delta @ axis
            if (
                abs(axis[1]) > 0.05
                or np.max(np.linalg.norm(delta - u[:, None] * axis, axis=1)) > 0.002
                or np.min(np.diff(u)) < -0.001
            ):
                raise ValueError("Nonlinear drawer stroke")
            slides.append(delta[-1].tolist())
    proof = {
        "owner": owner,
        "fixture": fixture,
        "parts": sorted(moving),
        "housing": sorted(housing),
        "slides": slides,
    }
    if fixture in ("coffe_maker", "mail"):
        proof["labels"] = [token(parts[j][2] + " " + shapes[j][1]) for j in sorted(moving)]
    if not verified(row, proof, motion["tracks"]):
        raise ValueError("Incomplete fixture assembly")
    return proof


def verified(row, proof, tracks):
    if not proof or proof.get("owner") != row["subject"].rsplit("_", 1)[1]:
        return False
    fixture = row["subject"].rsplit("_", 1)[0]
    if proof.get("fixture") != fixture or fixture not in (
        "nightstand",
        "desk",
        "coffe_maker",
        "mail",
    ):
        return False
    moving = [t["part"] for t in tracks]
    if (
        not moving
        or len(set(moving)) != len(moving)
        or sorted(moving) != proof.get("parts")
        or not proof.get("housing")
        or set(moving).intersection(proof["housing"])
    ):
        return False
    if row["action"] == "close":
        history = [
            v
            for v, args in row["events"]
            if args == [row["subject"]] and v in ("open", "close")
        ]
        if not history or history[-1] != "open":
            return False
    if fixture in ("coffe_maker", "mail"):
        labels = proof.get("labels", [])
        if fixture == "mail" or "labels" in proof:
            expected = ("envelopeflap", "mailflap") if fixture == "mail" else ("reservoirlid",)
            if len(labels) != len(moving) or not all(
                any(name in label for name in expected) for label in labels
            ):
                return False
        return proof.get("slides") == []
    try:
        slides = np.asarray(proof.get("slides"), dtype=float)
        return bool(
            slides.shape == (len(moving), 3)
            and np.isfinite(slides).all()
            and np.allclose(slides, slides[0], rtol=0, atol=0.002)
            and 0.02 <= np.linalg.norm(slides[0]) <= 1.2
            and abs(slides[0, 1]) <= 0.05 * np.linalg.norm(slides[0])
        )
    except (TypeError, ValueError):
        return False
