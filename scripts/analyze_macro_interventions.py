"""Verify that randomized macro intents cause distinct near-term consequences."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sc2_strategy.belief.dataset import load_directory, summarize_games
from sc2_strategy.belief.schema import (
    MACRO_ACTIONS,
    OBSERVATION_FEATURE_NAMES,
    PRIVILEGED_FEATURE_NAMES,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=23)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def feature_index(name: str) -> int:
    return PRIVILEGED_FEATURE_NAMES.index(name)


def outcome_matrix(game) -> np.ndarray:
    delta = game.next_privileged - game.privileged
    current = game.privileged
    following = game.next_privileged
    obs_delta = game.next_observation - game.observation

    def change(name: str) -> np.ndarray:
        return delta[:, feature_index(name)]

    opponent_army = (
        following[:, feature_index("opponent_army_minerals")]
        + 1.5 * following[:, feature_index("opponent_army_gas")]
        - current[:, feature_index("opponent_army_minerals")]
        - 1.5 * current[:, feature_index("opponent_army_gas")]
    )
    visible_units = OBSERVATION_FEATURE_NAMES.index("visible_enemy_units")
    visible_structures = OBSERVATION_FEATURE_NAMES.index("visible_enemy_structures")
    return np.column_stack(
        [
            change("own_count_worker") + 4 * change("own_count_base"),
            change("own_count_barracks")
            + change("own_count_marine")
            + change("own_count_marauder"),
            change("own_count_factory")
            + change("own_count_starport")
            + change("own_upgrade_count"),
            change("own_count_static_defense") + change("own_count_tank"),
            -change("own_army_to_enemy_main") / 20.0
            - opponent_army / 100.0
            + change("own_killed_minerals") / 100.0,
            obs_delta[:, visible_units] + obs_delta[:, visible_structures],
        ]
    ).astype(np.float32)


OUTCOME_NAMES = (
    "economy_investment",
    "production_growth",
    "tech_growth",
    "defense_growth",
    "pressure_damage",
    "visibility_gain",
)


def effect_matrix(actions: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    effects = np.zeros((len(MACRO_ACTIONS), len(OUTCOME_NAMES)))
    for action in range(len(MACRO_ACTIONS)):
        treated = actions == action
        effects[action] = outcomes[treated].mean(axis=0) - outcomes[~treated].mean(axis=0)
    return effects


def main() -> None:
    args = parse_args()
    games = load_directory(resolve(args.data_dir))
    per_game_actions = [game.action for game in games]
    per_game_outcomes = [outcome_matrix(game) for game in games]
    all_outcomes = np.concatenate(per_game_outcomes)
    scale = all_outcomes.std(axis=0)
    scale[scale < 1e-6] = 1.0
    standardized = [values / scale for values in per_game_outcomes]
    actions = np.concatenate(per_game_actions)
    outcomes = np.concatenate(standardized)
    estimate = effect_matrix(actions, outcomes)

    rng = np.random.default_rng(args.seed)
    bootstrap = np.empty((args.bootstrap, *estimate.shape))
    for iteration in range(args.bootstrap):
        sampled = rng.integers(0, len(games), len(games))
        sample_actions = np.concatenate([per_game_actions[index] for index in sampled])
        sample_outcomes = np.concatenate([standardized[index] for index in sampled])
        bootstrap[iteration] = effect_matrix(sample_actions, sample_outcomes)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    own_target = np.diag(estimate)
    target_is_positive = np.mean(np.diagonal(bootstrap, axis1=1, axis2=2) > 0, axis=0)
    payload = {
        "data": summarize_games(games),
        "interpretation": "standardized intention-to-treat difference versus all other randomized macro actions",
        "actions": {
            MACRO_ACTIONS[action]: {
                "assigned_intervals": int(np.sum(actions == action)),
                "target_outcome": OUTCOME_NAMES[action],
                "target_effect_sd": float(own_target[action]),
                "target_effect_95": [float(lower[action, action]), float(upper[action, action])],
                "bootstrap_probability_positive": float(target_is_positive[action]),
            }
            for action in range(len(MACRO_ACTIONS))
        },
        "effect_matrix_sd": estimate.tolist(),
        "outcome_names": list(OUTCOME_NAMES),
    }
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "macro_intervention_effects.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = output_dir / "macro_intervention_effects.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["action", "outcome", "effect_sd", "lower_95", "upper_95"])
        for action, action_name in enumerate(MACRO_ACTIONS):
            for outcome, outcome_name in enumerate(OUTCOME_NAMES):
                writer.writerow(
                    [
                        action_name,
                        outcome_name,
                        estimate[action, outcome],
                        lower[action, outcome],
                        upper[action, outcome],
                    ]
                )
    print(json.dumps(payload, indent=2), flush=True)
    print(f"interventions_written json={json_path} csv={csv_path}", flush=True)


if __name__ == "__main__":
    main()
