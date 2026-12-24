"""Shared declarative planning constraints for embodied agents."""


def __getattr__(name):
    # Graph declarations also import this package during compiler initialization.
    if name == "EmbodiedAgent":
        from .agent import EmbodiedAgent
        return EmbodiedAgent
    raise AttributeError(name)
