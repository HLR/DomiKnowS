"""Original-scene reconstruction and optional Unity physics instrumentation."""
from copy import deepcopy


def geometry_report(expected, observed, *, modified):
    """Distinguish a symbolic graph match from a physical reconstruction."""
    actual = {node["id"]: node for node in observed["nodes"]}
    missing, changed, unknown = [], [], []
    for node in expected["nodes"]:
        key = node["id"]
        other = actual.get(key)
        if other is None:
            missing.append(key)
            continue
        fields = ("prefab_name", "obj_transform", "bounding_box")
        if any(node.get(f) and node[f] != other.get(f) for f in fields):
            changed.append(key)
        elif any(not node.get(f) for f in fields):
            unknown.append(key)
    return dict(missing=missing, changed=changed, unknown=unknown, modified=modified,
                extra=sorted(set(actual)-{n["id"] for n in expected["nodes"]}))


def restore_prefabs(client, scene, failure, resolver):
    """Retry only exact assets. Never remove nodes, overwrite IDs or invent supports."""
    names = sorted(set(failure.get("missing_prefabs", ())))
    if not names or resolver is None:
        return False
    assets = resolver(tuple(names), deepcopy(scene))
    if not assets or set(assets) != set(names):
        return False
    if any(not a.get("asset_id") or not a.get("collider_id") for a in assets.values()):
        return False
    return client.install_prefabs(assets) is True


class UnityPreflight:
    """Bridge for a Unity build exposing verified collider identities and per-tick telemetry.

    The expected manifest comes from the original build, keyed by instance ID.
    Each value binds the prefab, collider geometry and reset transform.
    """
    def __init__(self, client, scene_sha256, manifest, *, modified):
        if modified is not False or not manifest or any(
                not all(row.get(k) for k in ("asset_id", "collider_id", "transform"))
                for row in manifest.values()):
            raise ValueError("Original Unity collider manifest required")
        self.client = client
        self.scene = scene_sha256
        self.manifest = deepcopy(manifest)

    def __call__(self, request):
        if request["engine"] != "unity" or request["scene_sha256"] != self.scene:
            raise ValueError("Wrong Unity reset")
        probe = getattr(self.client, "physics_preflight", None)
        if not callable(probe):
            return None
        response = probe(deepcopy(request))
        if response is None:
            return None
        if (response.get("manifest") != self.manifest or response.get("modified") is not False
                or response.get("request") != request):
            raise ValueError("Unity scene or controller state changed")
        return response["measurements"]
