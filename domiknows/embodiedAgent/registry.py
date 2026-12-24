"""Explicit capabilities. Configuration cannot import modules or run Python."""
from collections.abc import Mapping


class Registry:
    def __init__(self):
        self._entries = {}

    def register(self, kind, name, component):
        if not callable(component) or (kind, name) in self._entries:
            raise ValueError(f"Invalid or duplicate capability {kind}/{name}")
        self._entries[kind, name] = component
        return self

    def resolve(self, kind, name):
        try:
            return self._entries[kind, name]
        except KeyError:
            raise ValueError(f"Missing capability {kind}/{name}") from None


def read_field(record, field):
    for part in field.split("."):
        if not isinstance(record, Mapping) or part not in record:
            return None
        record = record[part]
    return record


def default_registry():
    return (Registry().register("protocol", "recorded_json", read_field)
            .register("executor", "symbolic", symbolic))


def symbolic(episode, action):
    """Apply flat Boolean effects to a local symbolic observation."""
    return {**episode.observation, **episode.config["actions"][action["name"]].get("effects", {})}
