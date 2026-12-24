"""Visual observation bindings."""
from domiknows.embodiedAgent.context import bind_context, field_reader
from .research.config import observation_context


def planner_context(domain, source=None, *, context=None):
    if domain != "vlabench":
        raise ValueError(f"Unknown planner domain: {domain!r}")
    get = field_reader(source)
    defaults = {
        "instruction": get("instruction", get("text", "")),
        "images": get("images", get("segmented_image_paths", ())),
        "entity_table": get("entity_table", get("entities", ())),
    }
    return observation_context(bind_context(source, defaults, context=context))
