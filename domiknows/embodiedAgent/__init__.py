"""Shared declarative planning constraints for embodied agents."""


def __getattr__(name):
    # Graph declarations also import this package during compiler initialization.
    if name == "EmbodiedAgent":
        from .agent import EmbodiedAgent
        return EmbodiedAgent
    if name in {"compile_temporal_constraints", "compile_temporal_graph", "compile_temporal_buchi", "TemporalProgram"}:
        from . import temporal
        return getattr(temporal, name)
    raise AttributeError(name)
