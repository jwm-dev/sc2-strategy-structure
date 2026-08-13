"""Fixed semantics for the hidden-commitment TvZ benchmark."""

from __future__ import annotations

from enum import IntEnum


class CommitmentBranch(IntEnum):
    """The opponent's mutually exclusive post-opening commitment."""

    ROACH_RAVAGER = 0
    MUTALISK = 1
    LING_FLOOD = 2


class CounterAction(IntEnum):
    """Strategic actions available to every benchmark controller.

    A counter doctrine is irreversible once selected. SCOUT spends an action and
    orbital energy but leaves the doctrine unlocked.
    """

    ANTI_ARMOR = 0
    ANTI_AIR = 1
    ANTI_SWARM = 2
    SCOUT = 3


BRANCHES = tuple(branch.name.lower() for branch in CommitmentBranch)
COUNTER_ACTIONS = tuple(action.name.lower() for action in CounterAction)
CORRECT_COUNTER = {
    CommitmentBranch.ROACH_RAVAGER: CounterAction.ANTI_ARMOR,
    CommitmentBranch.MUTALISK: CounterAction.ANTI_AIR,
    CommitmentBranch.LING_FLOOD: CounterAction.ANTI_SWARM,
}

# All branches construct the same tech and economy. At 200 s they diverge only in
# unit production. The first decision is late enough for the hidden composition
# to exist, and the 60 s interval makes a one-shot scan useful to recurrent memory
# without leaving its transient reveal in the next current observation.
COMMITMENT_SECONDS = 200
DECISION_START_SECONDS = 420
DECISION_INTERVAL_SECONDS = 60
PRODUCTION_END_SECONDS = 600
ATTACK_SECONDS = 660
DEFAULT_MAX_GAME_SECONDS = 1_500


def branch_advantages(branch: CommitmentBranch | None) -> list[float]:
    """Deterministic privileged teacher advantages for the four actions.

    These are action-relevance labels, not causal return estimates. They say which
    irreversible doctrine matches the true committed composition. SCOUT is an
    information action whose control value must be learned/evaluated from legal
    uncertainty rather than treated as the oracle's preferred action.
    """

    if branch is None:
        return [0.0, 0.0, 0.0, 0.0]
    values = [-1.0, -1.0, -1.0, -0.2]
    values[int(CORRECT_COUNTER[branch])] = 1.0
    return values
