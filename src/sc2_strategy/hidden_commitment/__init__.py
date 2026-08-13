"""Information-sensitive live SC2 benchmark.

The benchmark is deliberately narrower than the replay analyses: one TvZ setup,
one randomized hidden Zerg commitment, and three irreversible Terran responses.
"""

from .schema import CommitmentBranch, CounterAction

__all__ = ["CommitmentBranch", "CounterAction"]
