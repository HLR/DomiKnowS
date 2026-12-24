"""Stage orchestration and small tensor-based training recipes."""


RECIPES = {"supervised": ("supervised",), "dfa-aware": ("supervised", "dfa_loss"),
           "two-stage": ("supervised", "reinforcement")}


def stages(config):
    if config.keys() - {"stages", "recipe"}:
        raise ValueError("Unsupported training option")
    if "stages" in config and "recipe" in config:
        raise ValueError("Select stages or a recipe")
    if "stages" in config:
        items = config["stages"]
    else:
        items = RECIPES.get(config.get("recipe", "supervised"))
    if not items:
        raise ValueError("Empty or unknown training recipe")
    return tuple({"name": item} if isinstance(item, str) else dict(item) for item in items)


def action_mask(policy, labels, size):
    """Produce next-label masks along one accepted, unpadded reference trace."""
    import torch
    mask = torch.zeros((len(labels), size), dtype=torch.bool)
    state = policy.start_state
    for i, label in enumerate(labels):
        allowed = policy.allowed_tokens(state, remaining_steps=len(labels) - i)
        if int(label) not in allowed:
            raise ValueError(f"Reference rejected at label {i}")
        mask[i, list(allowed)] = True
        state = policy.step(state, int(label))
    if not policy.is_accepting(state):
        raise ValueError("Incomplete DFA training trace")
    return mask


def objective(stage, logits, batch):
    import torch
    from torch.nn import functional as F
    targets = batch["labels"]
    if stage == "supervised":
        return F.cross_entropy(logits.flatten(0, -2), targets.flatten())
    logp = logits.log_softmax(-1)
    if stage == "dfa_loss":
        mask = batch.get("allowed")
        if mask is None:
            mask = action_mask(batch["policy"], targets, logits.size(-1)).to(logits.device)
        if mask.dtype != torch.bool or mask.shape != logits.shape or not mask.any(-1).all():
            raise ValueError("Expected a nonempty Boolean DFA mask per prediction")
        return -logp.masked_fill(~mask, -torch.inf).logsumexp(-1).mean()
    if stage == "reinforcement":
        chosen = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        advantage = batch["advantage"].detach()
        if chosen.ndim > advantage.ndim:
            chosen = chosen.sum(-1)
        if chosen.shape != advantage.shape:
            raise ValueError("Advantage shape differs from policy samples")
        return -(chosen * advantage).mean()
    raise ValueError(f"Unknown training stage {stage}")


def train(agent, model, optimizer=None, batches=None, *, checkpoint=None, resume=False, stop_after=None):
    """batches(stage) supplies a fresh iterable per epoch, including on-policy RL samples."""
    import torch
    from .lifecycle import Stage, load_checkpoint, save_checkpoint
    if isinstance(model, Stage):
        if model.name not in ("supervised", "dfa_loss", "reinforcement", "controller"):
            raise ValueError(f"Unknown native stage {model.name}")
        if isinstance(model.model, torch.nn.Module):
            model.model.train()
        return model.operation()
    history = []
    if resume and not checkpoint:
        raise ValueError("Resuming requires a checkpoint path")
    if resume:
        saved = load_checkpoint(checkpoint)
        if saved["manifest"] != agent.manifest:
            raise ValueError("Checkpoint policy differs from current agent")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
    for i, stage in enumerate(agent.stages):
        if i < len(history):
            continue
        if stop_after is not None and i >= stop_after:
            break
        name = stage["name"]
        if "lr" in stage:
            for group in optimizer.param_groups:
                group["lr"] = stage["lr"]
        losses, domains = [], set()
        for epoch in range(stage.get("epochs", 1)):
            for batch in batches(stage):
                model.train()
                optimizer.zero_grad()
                logits = model(batch["inputs"])
                loss = objective(name, logits, batch)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite {name} loss")
                loss.backward()
                optimizer.step()
                losses.append(loss.detach().item())
                domains.add(batch.get("domain", agent.config.get("extends", "local")))
        if not losses:
            raise ValueError(f"No training samples for {name}")
        history.append(dict(stage=name, loss=sum(losses) / len(losses), domains=sorted(domains),
                            profile=agent.config["profile"], policy=agent.manifest["sha256"]))
        if checkpoint:
            save_checkpoint(dict(manifest=agent.manifest, history=history, model=model.state_dict(),
                                 optimizer=optimizer.state_dict()), checkpoint)
    return history
