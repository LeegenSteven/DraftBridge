"""Gate policies: what to do when the pending root already matches the context."""
from statistics import median


class CostGate:
    """Skip the draft only where drafting is slow relative to verification.

    The comparison uses the timings of the rounds drafted so far in this request, so no host is
    named here and one default serves all of them.
    """

    def __init__(self, rho, min_drafted):
        self.rho, self.min_drafted = rho, min_drafted
        self.rounds = []  # (drafting time with host synchronization, verification time)

    def observe(self, draft_ns, verify_ns):
        self.rounds.append((draft_ns, verify_ns))

    def decide(self):
        """Called on a root match. Returns whether to skip the draft, and why."""
        if len(self.rounds) < self.min_drafted:
            return False, dict(reason='warmup')
        ratio = median(d for d, _ in self.rounds) / median(v for _, v in self.rounds)
        return ratio >= self.rho, dict(reason='ratio', ratio=ratio)


class AlwaysSkip:
    """Send the retrieved chain on every root match."""

    def observe(self, draft_ns, verify_ns):
        pass

    def decide(self):
        return True, dict(reason='match')
