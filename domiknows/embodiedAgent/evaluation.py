"""Evaluate under the caller's original model mode, separating execution from planning."""
from collections import Counter
from contextlib import contextmanager


@contextmanager
def evaluating(*models):
    """Preserve mixed modes and restore each shared submodule only once."""
    roots = [m for m in models if m is not None and hasattr(m, "eval") and hasattr(m, "training")]
    modes = {}
    for model in roots:
        for module in model.modules() if hasattr(model, "modules") else (model,):
            modes.setdefault(id(module), (module, module.training))
    try:
        for model in roots:
            model.eval()
        yield
    finally:
        for module, mode in modes.values():
            if hasattr(module, "modules"):
                module.training = mode
            else:
                module.train(mode)


def evaluate(model, samples=None, score=None):
    import torch
    from .lifecycle import Stage
    stage = model if isinstance(model, Stage) else None
    if stage:
        model = stage.model
    totals = Counter()
    with evaluating(*(model if isinstance(model, tuple) else (model,))):
        if stage:
            return stage.operation()
        with torch.no_grad():
            for sample in samples:
                result = score(model, sample)
                totals["examples"] += 1
                for key in ("accepted", "task_success", "safety_cost", "interventions", "recoveries"):
                    if result.get(key) is not None:
                        totals[key] += result[key]
                        totals[key + "_observed"] += 1
    return dict(totals)
