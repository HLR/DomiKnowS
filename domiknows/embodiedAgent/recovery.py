"""Per-episode retry accounting. Never retry a command with an uncertain outcome."""
from dataclasses import dataclass, field


@dataclass
class Recovery:
    refresh_attempts: int = 1
    replans: int = 1
    attempts: list = field(default_factory=list, init=False)

    def take(self, kind, verdict):
        if getattr(self, kind) <= 0:
            return False
        setattr(self, kind, getattr(self, kind) - 1)
        self.attempts.append((kind, verdict.reason))
        return True
