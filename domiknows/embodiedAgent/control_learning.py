"""Franka dataset and live sensors use closed=1. Policy commands use open=1."""


def open_state(raw):
    """Convert once at the sensor boundary. Never convert action labels."""
    return 1.0 - raw


def policy_state(raw):
    if raw.shape[-1] != 7:
        return raw
    state = raw.clone()
    state[..., 6] = open_state(raw[..., 6])
    return state


def phase_objective(prediction, target, state, scale, contact=None):
    """Supervise approach, closure, hold and release from demonstrated chunks.

    The next closure waypoint is a training-only relative target. Commands
    indicate intent, not physical contact. Optional contact annotations weight
    measured holds without inferring contact from the aperture.
    """
    import torch
    import torch.nn.functional as F

    opened = target[..., 6]
    previous = torch.cat((open_state(state[:, -1:, 6]).to(opened), opened[:, :-1]), 1)
    closing = (previous >= .5) & (opened < .5)
    switching = (previous >= .5) != (opened >= .5)
    weights = 1. + 2. * switching.float()
    if contact is not None:
        if contact.shape != opened.shape:
            raise ValueError("Contact labels must match the action horizon")
        weights = weights + 2. * (contact.to(opened) > .5).float()
    # Open probabilities predict phases jointly with the preceding aperture.
    grip = F.binary_cross_entropy_with_logits(prediction[..., 6], opened, reduction="none")
    grip = (grip * weights).mean()
    horizon = opened.shape[1]
    index = torch.where(closing.any(1), closing.long().argmax(1), horizon - 1)
    rows = torch.arange(len(opened), device=opened.device)
    origin = state[:, -1, :3].to(prediction)
    goal = target[rows, index, :3] - origin
    reach = prediction[rows, index, :3] - origin
    extent = scale.reshape(-1)[:3] * (index + 1).unsqueeze(1)
    endpoint = F.smooth_l1_loss(reach / extent, (goal / extent).clamp(-1, 1))
    direction = 1 - F.cosine_similarity(reach.float(), goal.float(), dim=-1, eps=1e-4)
    useful = (goal.norm(dim=-1) > .003) & (reach.norm(dim=-1) > .001)
    return grip, endpoint + .1 * (direction * useful).mean()


class ProgressWindow:
    """Shorten the next open-loop chunk when motion stalls or IK drifts."""

    def __init__(self, patience=8):
        self.patience = patience
        self.idle = 0
        self.best = None

    def observe(self, progress, contact, advanced=False):
        if advanced:
            self.best = None
        if self.best is None or progress > self.best + .002 or contact or advanced:
            self.idle = 0
            self.best = max(progress, self.best) if self.best is not None else progress
        else:
            self.idle += 1
        return self.idle >= self.patience

    def retries(self, current, target, independent):
        from .controller import pose_retries
        attempts = list(pose_retries(current, target, independent=independent))
        if independent and self.idle >= self.patience:
            # Favor translation over in-place wrist rotation when stalled.
            import numpy as np
            attempts[1:] = sorted(attempts[1:], key=lambda x: -np.linalg.norm(x[1][:3] - current[:3]))
        yield from attempts
