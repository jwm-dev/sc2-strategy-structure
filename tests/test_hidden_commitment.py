from __future__ import annotations

import numpy as np

import sc2_strategy.hidden_commitment.controllers as controller_module
from sc2_strategy.belief.schema import (
    OBSERVATION_FEATURE_NAMES,
    PRIVILEGED_FEATURE_NAMES,
)
from sc2_strategy.hidden_commitment.controllers import (
    DeterministicExpertController,
    branch_from_observation,
    branch_from_privileged,
)
from sc2_strategy.hidden_commitment.schema import (
    CORRECT_COUNTER,
    CommitmentBranch,
    CounterAction,
    branch_advantages,
)


def vector(names, **values):
    output = np.zeros(len(names), dtype=np.float32)
    indices = {name: index for index, name in enumerate(names)}
    for name, value in values.items():
        output[indices[name]] = value
    return output


def test_privileged_branch_uses_units_not_shared_tech():
    shared_tech = vector(
        PRIVILEGED_FEATURE_NAMES,
        opponent_count_roach_tech=1,
        opponent_count_air_tech=1,
        opponent_count_bane_tech=1,
    )
    assert branch_from_privileged(shared_tech) is None
    shared_tech[PRIVILEGED_FEATURE_NAMES.index("opponent_count_mutalisk")] = 3
    assert branch_from_privileged(shared_tech) == CommitmentBranch.MUTALISK


def test_legal_structure_snapshots_do_not_reveal_branch():
    observation = vector(
        OBSERVATION_FEATURE_NAMES,
        enemy_snapshot_count_roach_tech=1,
        enemy_snapshot_count_air_tech=1,
        enemy_snapshot_count_bane_tech=1,
    )
    assert branch_from_observation(observation) is None
    observation[OBSERVATION_FEATURE_NAMES.index("enemy_visible_count_roach")] = 2
    assert branch_from_observation(observation) == CommitmentBranch.ROACH_RAVAGER


def test_legal_expert_scouts_once_then_falls_back():
    controller = DeterministicExpertController("observation")
    observation = np.zeros(len(OBSERVATION_FEATURE_NAMES), dtype=np.float32)
    privileged = np.zeros(len(PRIVILEGED_FEATURE_NAMES), dtype=np.float32)
    first, _ = controller.select(observation, privileged, -1)
    second, _ = controller.select(observation, privileged, int(first))
    assert first == CounterAction.SCOUT
    assert second == CounterAction.ANTI_ARMOR


def test_legal_expert_never_calls_privileged_detector(monkeypatch):
    def forbidden(_privileged):
        raise AssertionError("observation policy inspected privileged state")

    monkeypatch.setattr(controller_module, "branch_from_privileged", forbidden)
    controller = DeterministicExpertController("observation")
    observation = np.zeros(len(OBSERVATION_FEATURE_NAMES), dtype=np.float32)
    privileged = np.ones(len(PRIVILEGED_FEATURE_NAMES), dtype=np.float32)
    action, _ = controller.select(observation, privileged, -1)
    assert action == CounterAction.SCOUT


def test_teacher_advantage_matches_branch_counter():
    for branch, counter in CORRECT_COUNTER.items():
        advantages = branch_advantages(branch)
        assert int(np.argmax(advantages[:3])) == int(counter)
        assert advantages[int(counter)] == 1.0
