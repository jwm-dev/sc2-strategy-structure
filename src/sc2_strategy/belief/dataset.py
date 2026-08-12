"""Dataset loading for instrumented live-game macro transitions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .schema import OBSERVATION_FEATURE_NAMES, PRIVILEGED_FEATURE_NAMES


@dataclass
class GameSequence:
    game_id: str
    metadata: dict
    observation: np.ndarray
    privileged: np.ndarray
    next_observation: np.ndarray
    next_privileged: np.ndarray
    previous_action: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    terminal: np.ndarray
    opponent_commitment: np.ndarray
    scan_executed: np.ndarray

    @property
    def length(self) -> int:
        return len(self.action)


def load_game(path: Path) -> GameSequence:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["transitions"]
    if not rows:
        raise ValueError(f"No transitions in {path}")

    def matrix(key: str) -> np.ndarray:
        return np.asarray([row[key] for row in rows], dtype=np.float32)

    sequence = GameSequence(
        game_id=payload["game_id"],
        metadata=payload["metadata"],
        observation=matrix("observation"),
        privileged=matrix("privileged"),
        next_observation=matrix("next_observation"),
        next_privileged=matrix("next_privileged"),
        previous_action=np.asarray([row["previous_action"] for row in rows], dtype=np.int64),
        action=np.asarray([row["action"] for row in rows], dtype=np.int64),
        reward=np.asarray([row["reward"] for row in rows], dtype=np.float32),
        terminal=np.asarray([row["terminal"] for row in rows], dtype=bool),
        opponent_commitment=matrix("opponent_commitments"),
        scan_executed=np.asarray(
            [
                sum(
                    int(action.get("ability_id", -1)) == 399
                    for action in row.get("executed_own_api_actions", [])
                )
                for row in rows
            ],
            dtype=np.int64,
        ),
    )
    validate_sequence(sequence, path)
    return sequence


def validate_sequence(sequence: GameSequence, path: Path | None = None) -> None:
    source = str(path or sequence.game_id)
    if sequence.observation.shape[1] != len(OBSERVATION_FEATURE_NAMES):
        raise ValueError(f"Observation schema mismatch in {source}: {sequence.observation.shape}")
    if sequence.privileged.shape[1] != len(PRIVILEGED_FEATURE_NAMES):
        raise ValueError(f"Privileged schema mismatch in {source}: {sequence.privileged.shape}")
    arrays = (
        sequence.privileged,
        sequence.next_observation,
        sequence.next_privileged,
        sequence.reward,
        sequence.opponent_commitment,
    )
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError(f"Non-finite value in {source}")
    if not sequence.terminal[-1] or sequence.terminal[:-1].any():
        raise ValueError(f"Terminal markers are not a single final marker in {source}")
    if sequence.length > 1:
        obs_error = np.max(np.abs(sequence.next_observation[:-1] - sequence.observation[1:]))
        priv_error = np.max(np.abs(sequence.next_privileged[:-1] - sequence.privileged[1:]))
        if obs_error > 1e-5 or priv_error > 1e-5:
            raise ValueError(
                f"Nonrecursive recorded transitions in {source}: obs={obs_error}, priv={priv_error}"
            )
        if not np.array_equal(sequence.action[:-1], sequence.previous_action[1:]):
            raise ValueError(f"Previous-action recurrence mismatch in {source}")


def load_directory(directory: Path) -> list[GameSequence]:
    paths = sorted(directory.glob("*.json"))
    games = []
    failures = []
    for path in paths:
        try:
            games.append(load_game(path))
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            failures.append(f"{path.name}: {exc}")
    if failures:
        raise ValueError("Invalid rollout files:\n" + "\n".join(failures))
    if not games:
        raise FileNotFoundError(f"No valid game JSON files in {directory}")
    return games


def stable_split(
    games: list[GameSequence], validation_fraction: float = 0.2
) -> tuple[list[GameSequence], list[GameSequence]]:
    train, validation = [], []
    threshold = int(validation_fraction * 10_000)
    for game in games:
        bucket = int(hashlib.sha256(game.game_id.encode()).hexdigest()[:8], 16) % 10_000
        (validation if bucket < threshold else train).append(game)
    if not train or not validation:
        ordered = sorted(games, key=lambda game: game.game_id)
        cut = max(1, min(len(ordered) - 1, round(len(ordered) * validation_fraction)))
        validation, train = ordered[:cut], ordered[cut:]
    return train, validation


def summarize_games(games: list[GameSequence]) -> dict:
    results: dict[str, int] = {}
    opponents: dict[str, int] = {}
    maps: dict[str, int] = {}
    for game in games:
        result = game.metadata.get("result", "unknown")
        opponent = game.metadata.get("opponent", "unknown")
        map_name = game.metadata.get("map", "unknown")
        results[result] = results.get(result, 0) + 1
        opponents[opponent] = opponents.get(opponent, 0) + 1
        maps[map_name] = maps.get(map_name, 0) + 1
    return {
        "games": len(games),
        "transitions": sum(game.length for game in games),
        "results": results,
        "opponents": opponents,
        "maps": maps,
    }
