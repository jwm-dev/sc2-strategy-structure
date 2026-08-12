"""Export integrity, balance, synchronization, and action-coverage checks."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np

from sc2_strategy.belief.dataset import load_directory, summarize_games
from sc2_strategy.belief.schema import MACRO_ACTIONS

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    args = parse_args()
    directory = resolve(args.data_dir)
    games = load_directory(directory)
    lags = []
    schemas = collections.Counter()
    action_counts = np.zeros(len(MACRO_ACTIONS), dtype=np.int64)
    scan_counts = np.zeros(len(MACRO_ACTIONS), dtype=np.int64)
    file_bytes = 0
    for path in directory.glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        schemas[int(payload["schema_version"])] += 1
        file_bytes += path.stat().st_size
        for row in payload["transitions"]:
            lags.append(abs(int(row["privileged_loop_lag"])))
    for game in games:
        action_counts += np.bincount(game.action, minlength=len(MACRO_ACTIONS))
        for action, scans in zip(game.action, game.scan_executed, strict=True):
            scan_counts[action] += scans
    lag_array = np.asarray(lags)
    payload = {
        **summarize_games(games),
        "schema_versions": {str(key): value for key, value in sorted(schemas.items())},
        "raw_bytes": file_bytes,
        "actions": {
            name: {"intervals": int(action_counts[index]), "executed_scans": int(scan_counts[index])}
            for index, name in enumerate(MACRO_ACTIONS)
        },
        "absolute_privileged_lag_game_loops": {
            "median": float(np.median(lag_array)),
            "p95": float(np.quantile(lag_array, 0.95)),
            "max": int(lag_array.max()),
            "zero_fraction": float(np.mean(lag_array == 0)),
        },
    }
    output = resolve(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
