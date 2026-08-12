"""Summarize paired live-game tournaments and the recovered oracle gap."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from sc2_strategy.belief.schema import MACRO_ACTIONS, OBSERVATION_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
VISIBLE_INDICES = tuple(
    index
    for index, name in enumerate(OBSERVATION_FEATURE_NAMES)
    if name.startswith("enemy_visible_count_")
)


def commitment_entropy(row: dict) -> float | None:
    values = row.get("policy_info", {}).get("opponent_commitment_probability")
    if not values:
        return None
    probability = np.clip(np.asarray(values, dtype=float), 1e-8, 1 - 1e-8)
    entropy = -probability * np.log2(probability) - (1 - probability) * np.log2(
        1 - probability
    )
    return float(entropy.mean())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controllers", nargs="+", required=True, help="label=rollout_directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stem", default="live_tournament")
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=17)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def load_directory(directory: Path) -> dict[tuple, dict]:
    records = {}
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        key = (metadata["seed"], metadata["opponent"], metadata["map"])
        result = metadata["result"]
        score = 1.0 if result.endswith("Victory") else 0.5 if result.endswith("Tie") else 0.0
        records[key] = {
            "score": score,
            "result": result,
            "decisions": len(payload["transitions"]),
            "actions": [int(row["action"]) for row in payload["transitions"]],
            "scans": sum(
                int(api_action.get("ability_id", -1)) == 399
                for row in payload["transitions"]
                for api_action in row.get("executed_own_api_actions", [])
            ),
            "entropies": [commitment_entropy(row) for row in payload["transitions"]],
            "next_visible_after_scout": [
                float(np.asarray(row["next_observation"])[list(VISIBLE_INDICES)].sum())
                for row in payload["transitions"]
                if int(row["action"]) == MACRO_ACTIONS.index("scout")
            ],
            "path": str(path),
        }
    return records


def bootstrap_interval(values: np.ndarray, rng, count: int) -> list[float]:
    if not len(values):
        return [float("nan"), float("nan")]
    means = np.empty(count)
    for index in range(count):
        means[index] = rng.choice(values, size=len(values), replace=True).mean()
    return np.quantile(means, [0.025, 0.975]).tolist()


def paired_difference(
    left: np.ndarray,
    right: np.ndarray,
    rng: np.random.Generator,
    count: int,
) -> dict:
    differences = left - right
    return {
        "paired_games": len(differences),
        "score_rate_difference": float(differences.mean()),
        "score_rate_difference_bootstrap_95": bootstrap_interval(
            differences, rng, count
        ),
        "left_better": int(np.sum(differences > 0)),
        "equal": int(np.sum(differences == 0)),
        "right_better": int(np.sum(differences < 0)),
    }


def summary(records: dict, rng, bootstrap: int) -> dict:
    scores = np.asarray([record["score"] for record in records.values()])
    actions = [action for record in records.values() for action in record["actions"]]
    entropy_action = [
        (entropy, action)
        for record in records.values()
        for entropy, action in zip(record["entropies"], record["actions"], strict=True)
        if entropy is not None
    ]
    scout_index = MACRO_ACTIONS.index("scout")
    scout_entropies = [entropy for entropy, action in entropy_action if action == scout_index]
    other_entropies = [entropy for entropy, action in entropy_action if action != scout_index]
    next_visible_after_scout = [
        value
        for record in records.values()
        for value in record["next_visible_after_scout"]
    ]
    return {
        "games": len(scores),
        "wins": int(np.sum(scores == 1)),
        "ties": int(np.sum(scores == 0.5)),
        "losses": int(np.sum(scores == 0)),
        "win_rate": float(np.mean(scores == 1)) if len(scores) else None,
        "score_rate": float(scores.mean()) if len(scores) else None,
        "score_rate_bootstrap_95": bootstrap_interval(scores, rng, bootstrap),
        "decisions": sum(record["decisions"] for record in records.values()),
        "macro_action_counts": {
            name: actions.count(index) for index, name in enumerate(MACRO_ACTIONS)
        },
        "executed_scans": sum(record["scans"] for record in records.values()),
        "mean_commitment_entropy_bits": float(
            np.mean([entropy for entropy, _ in entropy_action])
        )
        if entropy_action
        else None,
        "mean_entropy_when_scout_selected": float(np.mean(scout_entropies))
        if scout_entropies
        else None,
        "mean_entropy_when_other_selected": float(np.mean(other_entropies))
        if other_entropies
        else None,
        "mean_next_visible_enemy_count_after_scout": float(
            np.mean(next_visible_after_scout)
        )
        if next_visible_after_scout
        else None,
    }


def stratified_summary(records: dict, rng, bootstrap: int) -> dict:
    output = summary(records, rng, bootstrap)
    output["by_opponent"] = {
        opponent: summary(
            {key: value for key, value in records.items() if key[1] == opponent},
            rng,
            bootstrap,
        )
        for opponent in sorted({key[1] for key in records})
    }
    output["by_map"] = {
        map_name: summary(
            {key: value for key, value in records.items() if key[2] == map_name},
            rng,
            bootstrap,
        )
        for map_name in sorted({key[2] for key in records})
    }
    return output


def main() -> None:
    args = parse_args()
    controllers = {}
    for value in args.controllers:
        label, separator, path = value.partition("=")
        if not separator:
            raise SystemExit(f"Controller must be label=directory: {value}")
        controllers[label] = load_directory(resolve(Path(path)))
    rng = np.random.default_rng(args.seed)
    summaries = {
        label: stratified_summary(records, rng, args.bootstrap)
        for label, records in controllers.items()
    }
    common_keys = set.intersection(*(set(records) for records in controllers.values()))
    paired = {label: np.asarray([records[key]["score"] for key in sorted(common_keys)]) for label, records in controllers.items()}
    pairwise = {
        f"{left}_minus_{right}": paired_difference(
            paired[left], paired[right], rng, args.bootstrap
        )
        for left, right in itertools.combinations(controllers, 2)
    }
    gap = None
    if {"observation", "belief", "oracle"}.issubset(paired):
        observation = paired["observation"]
        belief = paired["belief"]
        oracle = paired["oracle"]
        denominator = float(oracle.mean() - observation.mean())
        oracle_gap_interval = bootstrap_interval(
            oracle - observation, rng, args.bootstrap
        )
        gap_established = oracle_gap_interval[0] > 0
        naive_estimate = (
            float((belief.mean() - observation.mean()) / denominator)
            if denominator > 0
            else None
        )
        # Recovery only has its intended meaning when the paired interval establishes
        # a positive privileged-state performance gap on these contexts.
        estimate = naive_estimate if gap_established else None
        ratios = []
        for _ in range(args.bootstrap):
            indices = rng.integers(0, len(common_keys), len(common_keys))
            sample_denominator = oracle[indices].mean() - observation[indices].mean()
            if sample_denominator > 0.02:
                ratios.append(
                    (belief[indices].mean() - observation[indices].mean()) / sample_denominator
                )
        gap = {
            "paired_games": len(common_keys),
            "observation_score_rate": float(observation.mean()),
            "belief_score_rate": float(belief.mean()),
            "oracle_score_rate": float(oracle.mean()),
            "oracle_gap": denominator,
            "oracle_gap_bootstrap_95": oracle_gap_interval,
            "oracle_gap_established": gap_established,
            "naive_fraction_recovered": naive_estimate,
            "fraction_recovered": estimate,
            "fraction_recovered_bootstrap_95": np.quantile(ratios, [0.025, 0.975]).tolist()
            if ratios and gap_established
            else None,
            "valid_bootstrap_fraction": len(ratios) / args.bootstrap,
        }
    payload = {
        "controllers": summaries,
        "paired_common_games": len(common_keys),
        "paired_differences": pairwise,
        "oracle_gap_recovery": gap,
    }
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{args.stem}.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = output_dir / f"{args.stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["controller", "games", "wins", "ties", "losses", "win_rate", "score_rate"])
        for label, result in summaries.items():
            writer.writerow(
                [
                    label,
                    result["games"],
                    result["wins"],
                    result["ties"],
                    result["losses"],
                    result["win_rate"],
                    result["score_rate"],
                ]
            )
    print(json.dumps(payload, indent=2), flush=True)
    print(f"tournament_written json={json_path} csv={csv_path}", flush=True)


if __name__ == "__main__":
    main()
