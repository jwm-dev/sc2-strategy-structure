import numpy as np
import pandas as pd

from sc2_strategy.decision import (
    attach_event_window,
    binary_macro_actions,
    conditional_entropy_bits,
    entropy_bits,
)
from sc2_strategy.temporal import COMMITMENT_TARGETS


def _empty_action_row() -> dict[str, int]:
    return {
        f"own_action60_{target}": 0
        for target in COMMITMENT_TARGETS
    }


def test_event_windows_are_left_open_and_right_closed() -> None:
    rows = pd.DataFrame(
        [{"game_id": "g", "player_id": 1, "time_s": 100}]
    )
    events = pd.DataFrame(
        [
            ("g", 1, "expansion", 100),
            ("g", 1, "expansion", 101),
            ("g", 1, "expansion", 160),
            ("g", 1, "expansion", 161),
        ],
        columns=["game_id", "player_id", "category", "time_s"],
    )
    result = attach_event_window(rows, events, "player_id", 0, 60, "future")
    assert result.loc[0, "future_expansion"] == 2


def test_macro_actions_are_compositional() -> None:
    first = _empty_action_row()
    first["own_action60_expansion"] = 1
    first["own_action60_air_production"] = 1
    second = _empty_action_row()
    second["own_action60_upgrade"] = 1
    second["own_action60_defense"] = 1
    second["own_action60_advanced_army"] = 1
    actions = binary_macro_actions(pd.DataFrame([first, second]))
    np.testing.assert_array_equal(actions[0], [1, 1, 0, 0, 0])
    np.testing.assert_array_equal(actions[1], [0, 0, 1, 1, 1])


def test_empirical_information_rates() -> None:
    independent = np.array([0, 1, 0, 1])
    constant = np.zeros(4, dtype=int)
    assert entropy_bits(independent) == 1.0
    assert conditional_entropy_bits(independent, independent) == 0.0
    assert conditional_entropy_bits(independent, constant) == 1.0
