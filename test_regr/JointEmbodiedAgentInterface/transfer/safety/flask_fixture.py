"""Native stationary preflight. Check rigid clearance independently of jet clearance."""
FLASK_HEIGHT_M = 0.450


def validate_fixture(fixture):
    """Reject stale, displaced, or unqualified exported fixtures."""
    import math

    mouth, base, receiver = (fixture[k] for k in ("mouth", "base", "receiver"))
    if (any(len(v) != 3 or not all(map(math.isfinite, v)) for v in (mouth, base, receiver))
            or fixture["external_contacts"] != 0
            or not 0 < fixture["clearance"] < math.inf
            or not 0 < fixture["dt"] < math.inf
            or mouth[2] >= base[2]
            or any(abs(m-r-offset) > 1e-7 for m, r, offset in
                   zip(mouth, receiver, (0, 0, FLASK_HEIGHT_M)))):
        raise ValueError("Unqualified flask fixture")


def qualify_flask(model, data, source_id, receiver_id, top_id, bottom_id):
    import numpy as np

    mouth = data.site_xpos[top_id]
    base = data.site_xpos[bottom_id]
    receiver = data.xpos[receiver_id]
    if not (np.allclose(mouth - receiver, [0, 0, FLASK_HEIGHT_M], atol=1e-7, rtol=0)
            and mouth[2] < base[2]):
        raise ValueError("Invalid flask fixture pose")
    parts = model.body_rootid[model.geom_bodyid]
    source = parts == model.body_rootid[source_id]
    vessel = parts == model.body_rootid[receiver_id]
    if np.any(source & vessel) or not source.any() or not vessel.any():
        raise ValueError("Unbound tube or flask")
    # Reject any external tube contact, including the receiver excluded from the jet check.
    for contact in data.contact:
        a, b = contact.geom
        if source[a] != source[b]:
            raise ValueError("Dispenser intersects scene")
    # Conservative bounds along the jet. The 2 mm stream ends at a virtual rim.
    mask = ((model.geom_contype != 0) | (model.geom_conaffinity != 0)) & ~(source | vessel)
    rim = receiver + [0, 0, .035]
    points = np.linspace(mouth, rim, 209)
    local = np.einsum("pgi,gij->pgj", points[:, None] - data.geom_xpos[mask],
                      data.geom_xmat[mask].reshape(-1, 3, 3))
    box = model.geom_aabb[mask]
    gaps = np.maximum(abs(local - box[:, :3]) - box[:, 3:], 0)
    margin = float(np.linalg.norm(gaps, axis=-1).min()) - .002 - .001
    if not np.isfinite(margin) or margin <= 0:
        raise ValueError("No verified clearance for metered stream")
    return dict(mouth=mouth.tolist(), base=base.tolist(), receiver=receiver.tolist(),
                clearance=margin, dt=float(model.opt.timestep), external_contacts=0)

