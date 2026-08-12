from __future__ import annotations

import numpy as np

from sc2_strategy.belief.dataset import GameSequence, stable_split, validate_sequence
from sc2_strategy.belief.schema import (
    MACRO_ACTIONS,
    OBSERVATION_FEATURE_NAMES,
    PRIVILEGED_FEATURE_NAMES,
)


def fake_game(game_id: str, length: int = 3) -> GameSequence:
    observation = np.arange(
        length * len(OBSERVATION_FEATURE_NAMES), dtype=np.float32
    ).reshape(length, -1)
    privileged = np.arange(
        length * len(PRIVILEGED_FEATURE_NAMES), dtype=np.float32
    ).reshape(length, -1)
    return GameSequence(
        game_id=game_id,
        metadata={"result": "Result.Tie"},
        observation=observation,
        privileged=privileged,
        next_observation=np.concatenate([observation[1:], observation[-1:]]),
        next_privileged=np.concatenate([privileged[1:], privileged[-1:]]),
        previous_action=np.asarray([-1, 0, 1], dtype=np.int64),
        action=np.asarray([0, 1, 2], dtype=np.int64),
        reward=np.zeros(length, dtype=np.float32),
        terminal=np.asarray([False, False, True]),
        opponent_commitment=np.zeros((length, 6), dtype=np.float32),
        scan_executed=np.zeros(length, dtype=np.int64),
    )


def test_live_feature_schemas_are_unique() -> None:
    assert len(MACRO_ACTIONS) == 6
    assert len(OBSERVATION_FEATURE_NAMES) == len(set(OBSERVATION_FEATURE_NAMES))
    assert len(PRIVILEGED_FEATURE_NAMES) == len(set(PRIVILEGED_FEATURE_NAMES))
    assert "opponent_count_air_tech" in PRIVILEGED_FEATURE_NAMES
    assert "enemy_visible_count_air_tech" in OBSERVATION_FEATURE_NAMES


def test_recursive_sequence_validates() -> None:
    validate_sequence(fake_game("valid"))


def test_stable_split_is_deterministic_and_disjoint() -> None:
    games = [fake_game(f"game-{index}") for index in range(20)]
    first_train, first_validation = stable_split(games)
    second_train, second_validation = stable_split(list(reversed(games)))
    assert {game.game_id for game in first_train} == {game.game_id for game in second_train}
    assert {game.game_id for game in first_validation} == {
        game.game_id for game in second_validation
    }
    assert {game.game_id for game in first_train}.isdisjoint(
        game.game_id for game in first_validation
    )
