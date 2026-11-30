"""Training-only evidence for a compiled, soft pick-source preference."""

from functools import lru_cache

from test_regr.VLABenchAgentInterface.object_grounding import (
    _category_named,
    instruction_object_constraints,
    scene_objects,
)
from test_regr.VLABenchAgentInterface.official.selection_graph import build_selection_graph
from test_regr.VLABenchAgentInterface.official.selection_observations import (
    _before,
    _layer,
    selection_request,
)


@lru_cache(maxsize=1)
def ordinal_graph():
    return build_selection_graph("preference_training_ordinal")


def pick_source_evidence(instruction, scene, entities, markers):
    """Return a supported ID and observed weaker IDs, or abstain.

    Scene identity/class annotations are paired with verified visible tags for
    training supervision. The ordinal rule uses the first view's strict image
    order. Neither scene annotations nor these preferences enter generation.
    """
    objects = scene_objects(scene, entities)
    known = {obj.object_id for obj in objects if obj.kind}
    visible = known & {marker["id"] for marker in markers}
    request = selection_request(instruction)
    if request is None:
        named = instruction_object_constraints(instruction, objects)
        if "pick: explicit scene object name in source clause" not in named.evidence:
            return None
        candidates = named.ids("pick", "target_entity_name", len(entities))
        if len(candidates) != 1 or candidates[0] not in visible:
            return None
        return "explicit_name", candidates[0], visible - {candidates[0]}
    if request["kind"] != "spatial":
        return None

    group = {obj.object_id for obj in objects if _category_named(obj.kind, request["noun"])}
    boxes = {
        marker["id"]: (x, y, x + width, y + height)
        for marker in markers
        if marker["view"] == 0 and not marker.get("background_occluded")
        for x, y, width, height in (marker["box"],)
    }
    if len(group) < 2 or not group <= boxes.keys():
        return None
    if request["layer"] is not None:
        group = _layer(group, boxes, request["layer"])
    rank = request["rank"]
    if not 1 <= rank <= len(group):
        return None
    precedes = {
        (a, b) for a in group for b in group
        if a != b and _before(boxes[a], boxes[b], request["start"])
    }
    if len(precedes) != len(group) * (len(group) - 1) // 2:
        return None
    admitted = ordinal_graph().admitted(sorted(group), rank=rank, members=group, precedes=precedes)
    if len(admitted) != 1:
        return None
    return "compiled_ordinal", admitted[0], group - {admitted[0]}
