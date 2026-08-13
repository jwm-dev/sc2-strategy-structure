"""Offline diagnostics for control models on held-out randomized live games."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from sc2_strategy.belief.dataset import load_directory, stable_split, summarize_games
from sc2_strategy.belief.models import load_artifact
from sc2_strategy.belief.schema import (
    MACRO_ACTIONS,
    OBSERVATION_FEATURE_NAMES,
    OPPONENT_COMMITMENT_NAMES,
    PRIVILEGED_FEATURE_NAMES,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--artifacts", nargs="+", required=True, help="label=path pairs")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def portable_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def parse_artifacts(values: list[str]) -> dict[str, Path]:
    output = {}
    for value in values:
        label, separator, path = value.partition("=")
        if not separator:
            raise SystemExit(f"Artifact must be label=path: {value}")
        output[label] = resolve(Path(path))
    return output


def binary_metrics(target: np.ndarray, probability: np.ndarray) -> dict:
    if target.min() == target.max():
        roc_auc = None
    else:
        roc_auc = float(roc_auc_score(target, probability))
    average_precision = float(average_precision_score(target, probability)) if target.any() else None
    return {
        "prevalence": float(target.mean()),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "brier": float(np.mean((probability - target) ** 2)),
    }


def evaluate_artifact(label: str, path: Path, games, device: str) -> tuple[dict, dict]:
    model, obs_scaler, priv_scaler, metadata = load_artifact(path, device)
    drop_action = metadata.get("training_config", {}).get("drop_action_history", False)
    predicted_privileged = []
    predicted_future = []
    target_privileged = []
    target_future = []
    predicted_commitment = []
    target_commitment = []
    greedy_action = []
    behavior_action = []
    q_margin = []
    future_error_by_action: dict[int, list[float]] = {index: [] for index in range(6)}

    with torch.inference_mode():
        for game in games:
            observation = obs_scaler.transform(game.observation)[None]
            privileged = priv_scaler.transform(game.privileged)[None]
            previous_action = game.previous_action.copy()
            if drop_action:
                previous_action.fill(-1)
            actions = game.action
            outputs = model.forward_sequence(
                torch.from_numpy(observation).to(device),
                torch.from_numpy(privileged).to(device),
                torch.from_numpy(previous_action[None]).to(device),
                torch.from_numpy(actions[None]).to(device),
            )
            current_prediction = outputs["privileged"][0].cpu().numpy()
            future_prediction = outputs["future"][0].cpu().numpy()
            commitment_probability = torch.sigmoid(outputs["opponent"])[0].cpu().numpy()
            q = outputs["q"][0].cpu().numpy()
            predicted_privileged.append(current_prediction * priv_scaler.scale + priv_scaler.mean)
            predicted_future.append(future_prediction * priv_scaler.scale + priv_scaler.mean)
            target_privileged.append(game.privileged)
            target_future.append(game.next_privileged)
            predicted_commitment.append(commitment_probability)
            target_commitment.append(game.opponent_commitment)
            greedy_action.append(q.argmax(axis=1))
            behavior_action.append(actions)
            sorted_q = np.sort(q, axis=1)
            q_margin.append(sorted_q[:, -1] - sorted_q[:, -2])
            normalized_future_error = np.mean(
                np.abs(future_prediction - priv_scaler.transform(game.next_privileged)), axis=1
            )
            for action, error in zip(actions, normalized_future_error, strict=True):
                future_error_by_action[int(action)].append(float(error))

    predicted_privileged_array = np.concatenate(predicted_privileged)
    target_privileged_array = np.concatenate(target_privileged)
    predicted_future_array = np.concatenate(predicted_future)
    target_future_array = np.concatenate(target_future)
    commitment_probability = np.concatenate(predicted_commitment)
    commitment_target = np.concatenate(target_commitment)
    greedy = np.concatenate(greedy_action)
    behavior = np.concatenate(behavior_action)
    current_raw_mae = np.mean(np.abs(predicted_privileged_array - target_privileged_array), axis=0)
    future_raw_mae = np.mean(np.abs(predicted_future_array - target_future_array), axis=0)
    current_normalized_mae = current_raw_mae / priv_scaler.scale
    future_normalized_mae = future_raw_mae / priv_scaler.scale
    hidden_indices = [
        index
        for index, name in enumerate(PRIVILEGED_FEATURE_NAMES)
        if name.startswith("opponent_") or name in {
            "army_centroid_distance",
            "enemy_army_to_own_main",
            "army_value_advantage",
            "worker_advantage",
            "base_advantage",
        }
    ]
    ranked_hidden = sorted(hidden_indices, key=lambda index: current_normalized_mae[index], reverse=True)
    entropy = -commitment_probability * np.log2(np.clip(commitment_probability, 1e-8, 1)) - (
        1 - commitment_probability
    ) * np.log2(np.clip(1 - commitment_probability, 1e-8, 1))
    row_entropy = entropy.mean(axis=1)
    scout_selected = greedy == MACRO_ACTIONS.index("scout")
    result = {
        "label": label,
        "artifact": portable_path(path),
        "kind": model.config.kind,
        "latent_dim": model.config.latent_dim,
        "drop_action_history": bool(drop_action),
        "transitions": len(greedy),
        "current_privileged_normalized_mae": float(current_normalized_mae.mean()),
        "future_privileged_normalized_mae": float(future_normalized_mae.mean()),
        "hidden_current_normalized_mae": float(current_normalized_mae[hidden_indices].mean()),
        "greedy_behavior_agreement": float(np.mean(greedy == behavior)),
        "greedy_action_counts": np.bincount(greedy, minlength=6).tolist(),
        "mean_q_margin": float(np.concatenate(q_margin).mean()),
        "mean_commitment_entropy_bits": float(entropy.mean()),
        "mean_entropy_when_scout_selected": float(row_entropy[scout_selected].mean())
        if scout_selected.any()
        else None,
        "mean_entropy_when_other_selected": float(row_entropy[~scout_selected].mean())
        if (~scout_selected).any()
        else None,
        "scout_selection_count": int(scout_selected.sum()),
        "commitments": {
            name: binary_metrics(commitment_target[:, index], commitment_probability[:, index])
            for index, name in enumerate(OPPONENT_COMMITMENT_NAMES)
        },
        "future_error_by_behavior_action": {
            MACRO_ACTIONS[action]: {
                "n": len(values),
                "mean_normalized_mae": float(np.mean(values)) if values else None,
                "standard_error": float(np.std(values, ddof=1) / math.sqrt(len(values)))
                if len(values) > 1
                else None,
            }
            for action, values in future_error_by_action.items()
        },
        "worst_hidden_features": [
            {
                "feature": PRIVILEGED_FEATURE_NAMES[index],
                "current_raw_mae": float(current_raw_mae[index]),
                "current_normalized_mae": float(current_normalized_mae[index]),
                "future_raw_mae": float(future_raw_mae[index]),
                "future_normalized_mae": float(future_normalized_mae[index]),
            }
            for index in ranked_hidden[:20]
        ],
    }
    arrays = {
        "greedy": greedy,
        "current_normalized_mae": current_normalized_mae,
        "future_normalized_mae": future_normalized_mae,
    }
    return result, arrays


def scouting_randomization_diagnostic(games) -> dict:
    visible_units = OBSERVATION_FEATURE_NAMES.index("visible_enemy_units")
    visible_structures = OBSERVATION_FEATURE_NAMES.index("visible_enemy_structures")
    records: dict[int, list[tuple[float, int]]] = {index: [] for index in range(6)}
    for game in games:
        for index, action in enumerate(game.action):
            current_visibility = (
                game.observation[index, visible_units] + game.observation[index, visible_structures]
            )
            next_visibility = (
                game.next_observation[index, visible_units]
                + game.next_observation[index, visible_structures]
            )
            records[int(action)].append(
                (float(next_visibility - current_visibility), int(game.scan_executed[index]))
            )
    return {
        MACRO_ACTIONS[action]: {
            "n": len(values),
            "mean_next_visibility_gain": float(np.mean([value[0] for value in values]))
            if values
            else None,
            "intervals_with_scan": int(sum(value[1] > 0 for value in values)),
            "mean_scan_count": float(np.mean([value[1] for value in values]))
            if values
            else None,
            "standard_error": float(np.std([value[0] for value in values], ddof=1) / math.sqrt(len(values)))
            if len(values) > 1
            else None,
        }
        for action, values in records.items()
    }


def main() -> None:
    args = parse_args()
    all_games = load_directory(resolve(args.data_dir))
    _, games = stable_split(all_games, args.validation_fraction)
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    results = {}
    arrays = {}
    for label, path in parse_artifacts(args.artifacts).items():
        results[label], arrays[label] = evaluate_artifact(label, path, games, device)
    oracle_labels = [label for label, result in results.items() if result["kind"] == "oracle"]
    if oracle_labels:
        oracle = arrays[oracle_labels[0]]["greedy"]
        for label, result in results.items():
            result["greedy_oracle_agreement"] = float(
                np.mean(arrays[label]["greedy"] == oracle)
            )

    payload = {
        "held_out_data": summarize_games(games),
        "models": results,
        "randomized_scouting": scouting_randomization_diagnostic(games),
    }
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "belief_model_diagnostics.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    csv_path = output_dir / "belief_model_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "kind",
                "latent_dim",
                "current_privileged_normalized_mae",
                "future_privileged_normalized_mae",
                "hidden_current_normalized_mae",
                "greedy_oracle_agreement",
                "mean_commitment_entropy_bits",
            ],
        )
        writer.writeheader()
        for result in results.values():
            writer.writerow({field: result.get(field) for field in writer.fieldnames})
    print(json.dumps(payload, indent=2), flush=True)
    print(f"diagnostics_written json={json_path} csv={csv_path}", flush=True)


if __name__ == "__main__":
    main()
