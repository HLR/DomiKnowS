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


def phase_objective(prediction, target, state, scale, contact=None, waypoint=None):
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
    relative = relative_grasp_loss(prediction, target, origin, index, closing.any(1))
    if waypoint is not None:
        # A separate visual regression head, supervised only at demonstrated closures.
        error = F.smooth_l1_loss(waypoint.float() / .05, goal.float() / .05, reduction="none")
        valid = closing.any(1)
        # A small absolute error can still point away from a nearby object.
        angle = 1 - F.cosine_similarity(waypoint.float(), goal.float(), dim=-1, eps=.001)
        # Train both localization paths in the same robot-relative frame.
        # Supervise the action at closure explicitly, even on long chunks.
        closure = F.smooth_l1_loss(reach.float() / .025, goal.float() / .025, reduction="none")
        cost = error.mean(-1) + .25 * angle * (goal.norm(dim=-1) > .015) + .35 * closure.mean(-1)
        endpoint = endpoint + (cost * valid).sum() / valid.sum().clamp_min(1)
    return grip, endpoint + .1 * (direction * useful).mean() + .35 * relative


def condition_views(views, task):
    """Task-conditioned pooling for encoders producing one vector per camera."""
    import torch
    import torch.nn.functional as F

    scores = F.cosine_similarity(views.float(), task[:, None, None].float(), dim=-1)
    weights = torch.softmax(scores * 4., dim=2).to(views)
    return (weights[..., None] * views).sum(2)


def relative_grasp_loss(prediction, target, origin, index, valid):
    """Align the image-conditioned approach to the demonstrated first closure.

    The same observation anchors every predicted pose in this chunk. Learn
    remaining displacement at multiple horizons, ignoring chunks with no closure.
    """
    import torch
    import torch.nn.functional as F

    rows = torch.arange(len(index), device=index.device)
    goal = target[rows, index, :3].float()
    forecast = prediction[rows, index, :3].float()
    history = torch.cat((origin[:, None].float(), target[:, :-1, :3].float()), 1)
    mask = (torch.arange(target.shape[1], device=index.device)[None] <= index[:, None]) & valid[:, None]
    predicted_history = torch.cat((origin[:, None].float(), prediction[:, :-1, :3].float()), 1)
    displacement = goal[:, None] - history
    distance = displacement.norm(dim=-1, keepdim=True).clamp_min(.02)
    error = F.smooth_l1_loss((forecast[:, None] - predicted_history) / distance,
                             displacement / distance, reduction="none").mean(-1)
    return (error * mask).sum() / mask.sum().clamp_min(1)


class GraspFeedback:
    """Track a predicted closure waypoint and a measured lift independently."""
    def __init__(self):
        self.target = None
        self.age = self.stale = 0
        self.last_distance = None
        self.anchor = None
        self.slip = 0.
        self.force_samples = []
        self.settle = 0
        self.proximity = 0
        self.confident = False
        self.confirmed = self.retained = self.lifted = False
        self.lost = self.high = self.transport = self.bilateral = 0
        self.origin = self.wrist = None
        self.release_pending = self.releasing = False

    def stable_contact(self, opposed, force):
        """Require three consecutive supported samples before acquisition."""
        import math
        if not opposed or force is None or not math.isfinite(force) or force <= 0:
            self.force_samples.clear()
            return False
        self.force_samples = (self.force_samples + [float(force)])[-3:]
        # Relative stability avoids a single global force threshold across assets.
        return len(self.force_samples) == 3 and min(self.force_samples) >= .35 * max(self.force_samples)

    def forecast(self, chunk, estimate=None):
        import numpy as np
        if self.confirmed or self.bilateral:
            return
        close = np.flatnonzero(chunk[:, 6] < .5)
        visual = estimate is not None and np.isfinite(estimate).all()
        if not len(close):
            self.age += 1
            self.confident = False
            if self.age > 3 or self.stale >= 4:
                self.target = None
            # The head is trained on closure chunks only. An open chunk may
            # refine a recent consistent estimate but cannot create one.
            if visual and self.target is not None and np.linalg.norm(estimate - self.target) < .04:
                self.target = .8 * self.target + .2 * estimate
            return
        point = chunk[close[0], :3].copy()
        if not np.isfinite(point).all():
            self.target = None
            return
        self.confident = visual and np.linalg.norm(estimate - point) < .04
        if visual and np.linalg.norm(estimate - point) < .12:
            point = .4 * point + .6 * estimate
        if self.target is not None and self.stale < 4 and np.linalg.norm(point - self.target) < .06:
            point = .65 * self.target + .35 * point
        if self.target is None or np.linalg.norm(point - self.target) > .025:
            self.proximity = 0
        self.target, self.age = point, 0

    def track(self, start, actual):
        """Progress against a fixed forecast over the executed step."""
        import numpy as np
        if self.target is None or self.confirmed:
            self.stale = 0
            self.last_distance = None
            return
        distance = np.linalg.norm(self.target - actual[:3])
        improved = np.linalg.norm(self.target - start[:3]) - distance > .001
        self.stale = 0 if improved or distance < .012 else self.stale + 1
        self.last_distance = float(distance)
        self.proximity = self.proximity + 1 if distance <= .025 else 0

    def command(self, current, proposed, skill):
        import numpy as np
        result = proposed.copy()
        self.release_pending = False
        if self.confirmed:
            self.release_pending = self.lifted and (
                skill in ("release", "open_gripper") or
                (skill in ("place", "insert") and proposed[6] >= .5))
            result[6] = float(self.release_pending)
            if not self.lifted:
                # Stabilize orientation and close the loop on achieved height.
                result[:6] = current[:6]
                if self.wrist is not None:
                    result[3:6] = self.wrist
                if self.anchor is not None:
                    result[:2] += np.clip(self.anchor - current[:2], -.002, .002)
                if self.slip > .008 and self.origin is not None and not self.high:
                    # Lower toward the acquisition height before attempting another lift.
                    result[2] -= min(.003, max(0., result[2] - self.origin[0]))
                elif not self.settle and not self.high and not self.lost and self.transport < 20:
                    result[2] += .008 if self.slip < .004 else .002
        elif skill == "pick" and self.bilateral:
            result[:6] = current[:6]
            result[6] = 0.
        elif skill == "pick" and self.target is not None:
            delta = self.target - current[:3]
            distance = np.linalg.norm(delta)
            # Align laterally before the final descent. Never let a predicted
            # motion away from the waypoint override the corrective step.
            if np.linalg.norm(delta[:2]) > .035 and delta[2] < 0:
                delta[2] = max(delta[2] + .03, min(0., delta[2] * .2))
            step = delta * min(1., .025 / max(distance, 1e-6))
            learned = proposed[:3] - current[:3]
            if self.stale < 3 and np.linalg.norm(learned - delta) < np.linalg.norm(delta):
                step = .75 * step + .25 * learned * min(1., .025 / max(np.linalg.norm(learned), 1e-6))
            result[:3] = current[:3] + step
            if self.stale >= 3:
                result[3:6] = current[3:6]
            if self.confident and distance <= .025 and self.proximity >= 2:
                result[6] = 0.
                result[:6] = current[:6]
            elif distance > .02:
                result[6] = 1.
            elif distance < .012 and not self.age:
                result[6] = 0.
        return result

    def observe(self, contact, confirmed, height_gain, *, actual=None, executed_open=False,
                measured_force=False):
        if self.confirmed and self.release_pending and executed_open:
            self.releasing = True
            self.confirmed = self.retained = self.lifted = False
            self.high = self.bilateral = 0
            self.target = None
            return False
        if self.confirmed:
            self.transport += 1
            if self.settle:
                self.settle = self.settle - 1 if contact else 2
        if confirmed and not self.confirmed:
            self.confirmed = True
            self.releasing = False
            self.transport = self.high = self.lost = 0
            self.lifted = False
            self.origin = None if actual is None or height_gain is None else (float(actual[2]), height_gain)
            self.wrist = None if actual is None else actual[3:6].copy()
            self.anchor = None if actual is None else actual[:2].copy()
            self.slip = 0.
            self.settle = 2 if measured_force else 0
        if not self.confirmed:
            return False
        moving = actual is None
        if actual is not None and self.origin is not None and height_gain is not None:
            dz = float(actual[2]) - self.origin[0]
            rise = height_gain - self.origin[1]
            self.slip = abs(dz - rise)
            moving = dz >= .05 and rise >= .05 and self.slip <= .015
        self.high = self.high + 1 if contact and moving and height_gain is not None and height_gain >= .05 else 0
        self.retained = self.high >= 3
        self.lifted |= self.retained
        self.lost = 0 if contact else self.lost + 1
        if self.lost >= 3 or (self.lost and self.slip > .015) or (not self.lifted and self.transport >= 20):
            self.force_samples.clear()
            self.bilateral = 0
            self.target = None
            self.confirmed = False
            self.lost = 0
            return True
        return False


class ProgressWindow:
    """Shorten the next open-loop chunk when motion stalls or IK drifts."""

    def __init__(self, patience=8, cooldown=16, *, previous=False):
        self.patience = patience
        self.cooldown = cooldown
        self.previous = previous
        from collections import deque
        self.rejected = deque(maxlen=32)
        self.trace = deque(maxlen=64)
        self.skipped = 0
        self.replans = 0
        self.off_target = 0
        self.events = []
        self.after = 0
        self.suppressed = deque(maxlen=32)
        self.idle = self.wait = self.stalls = self.phase = self.hold = 0
        self.best = None
        self.origin = None

    def observe(self, progress, contact, advanced=False):
        if advanced:
            self.best = None
            self.wait = self.stalls = self.phase = self.hold = 0
            self.origin = None
        if not self.previous:
            self.wait = max(0, self.wait - 1)
            if contact and not advanced:
                self.hold = 4
                self.phase = self.stalls = 0
                self.origin = None
        if self.best is None or progress > self.best + .002 or contact or advanced:
            self.idle = 0
            self.best = progress if self.best is None else max(progress, self.best)
            if not self.previous:
                self.stalls = self.phase = 0
                self.origin = None
        else:
            self.idle += 1
        if self.previous:
            return self.idle >= self.patience
        if self.wait or self.idle < self.patience:
            return False
        # Compare with a local baseline after replanning, so an earlier peak
        # cannot keep the controller permanently flagged after a retreat.
        self.best = progress
        self.idle = 0
        self.wait = self.cooldown
        self.stalls += 1
        if self.stalls >= 2:
            self.phase = 1
        return True

    def approach(self, current, proposed, skill):
        """Bounded local pick retry, using proprioception and contact only.

        Offset a stalled approach, descend to the original height, then
        close. The normal pose limits and IK checks still apply to every step.
        """
        import numpy as np
        if self.previous or skill != "pick":
            self.phase = self.hold = 0
            self.origin = None
            return proposed
        if self.hold:
            self.hold -= 1
            return np.r_[current[:6], 0.]
        if not self.phase:
            return proposed
        if self.phase == 1:
            self.origin = np.array(current[:6], dtype=float, copy=True)
        pose = np.r_[self.origin, 1.]
        direction = ((1, 0), (-1, 0), (0, 1), (0, -1))[(self.stalls - 2) % 4]
        if self.phase <= 3:
            pose[2] += .012
        if self.phase >= 2:
            pose[:2] += .012 * np.asarray(direction)
        if self.phase >= 5:
            pose[6] = 0.
        self.phase = self.phase + 1 if self.phase < 8 else 0
        return pose

    def retries(self, current, target, independent, *, rejected_chunks=0, approach=False):
        from .controller import pose_retries
        attempts = list(pose_retries(current, target, independent=independent))
        if independent and not self.previous and self.off_target >= 3:
            import numpy as np
            # First try translation with the current wrist. Retain the full
            # bounded ladder if these poses cannot be solved.
            attempts.sort(key=lambda x: (np.linalg.norm(x[1][3:6] - current[3:6]),
                                         -np.linalg.norm(x[1][:3] - current[:3])))
        elif independent and self.idle >= self.patience:
            # Favor translation over in-place wrist rotation when stalled.
            import numpy as np
            attempts[1:] = sorted(attempts[1:], key=lambda x: -np.linalg.norm(x[1][:3] - current[:3]))
        # Only consult failures from earlier chunks. Nearby projections
        # of this command must still get their own solver call.
        previous = set(self.rejected)
        if (independent and not self.previous and approach and rejected_chunks
                and target[6] >= .5):
            # A rejected chunk cannot advance the starting pose. Change the
            # direction rather than merely shortening the same motion again.
            import numpy as np
            from .controller import alternate_approaches
            attempts = list(alternate_approaches(current, target, rejected_chunks)) + attempts
            self.replans += 1
        fresh = False
        for scale, pose in attempts:
            if independent and not self.previous and self.pose_key(current, pose) in previous:
                self.skipped += 1
                self.suppressed.append(pose.tolist())
                continue
            fresh = True
            yield scale, pose
        if not fresh and attempts:
            # Retry a small translation along a different axis, preserving
            # aperture and orientation. Always pass through the normal IK gate.
            import numpy as np
            self.replans += 1
            delta = target[:3] - current[:3]
            for axis in np.argsort(-np.abs(delta)):
                if abs(delta[axis]) > 1e-5:
                    pose = np.r_[current[:6], target[6]]
                    pose[axis] += np.clip(delta[axis] * .375, -.006, .006)
                    yield .375, pose
            if np.linalg.norm(delta) <= 2e-5:
                yield attempts[-1]

    @staticmethod
    def pose_key(current, target):
        import numpy as np
        units = np.array([.0001] * 3 + [.001] * 3)
        return tuple(np.rint(np.r_[current[:6] / units, target[:6] / units]))

    def reject(self, current, pose, error):
        self.rejected.append(self.pose_key(current, pose))
        self.trace.append(dict(start=current[:6].tolist(), requested=pose.tolist(), error=str(error)[:200]))

    def measured(self, pose, actual, contact, streak, height, **sensors):
        import numpy as np
        self.trace.append(dict(requested=pose.tolist(), achieved=actual[:6].tolist(),
                               position_error_m=float(np.linalg.norm(pose[:3] - actual[:3])),
                               contact=None if contact is None else bool(contact),
                               streak=int(streak), height_gain_m=height, **sensors))
        if self.after:
            self.events[-1]["after"].append(self.trace[-1])
            self.after -= 1

    def mark(self, event, step):
        self.events.append(dict(event=event, step=step, before=list(self.trace)[-10:], after=[]))
        self.after = 10
