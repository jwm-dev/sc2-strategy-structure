"""Render the selected live-controller figures used by REPORT.md."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tournament", type=Path, required=True)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--interventions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_tournament(payload: dict, output: Path) -> None:
    controllers = payload["controllers"]
    preferred = [label for label in ("observation", "belief", "oracle") if label in controllers]
    labels = preferred + [label for label in controllers if label not in preferred]
    values = np.asarray([controllers[label]["score_rate"] for label in labels])
    intervals = np.asarray([controllers[label]["score_rate_bootstrap_95"] for label in labels])
    errors = np.vstack([values - intervals[:, 0], intervals[:, 1] - values])
    fig, axis = plt.subplots(figsize=(7.2, 4.4))
    colors = ["#718096", "#2b6cb0", "#c05621"] + ["#805ad5"] * max(0, len(labels) - 3)
    axis.bar(np.arange(len(labels)), values, color=colors[: len(labels)], yerr=errors, capsize=5)
    axis.set_xticks(np.arange(len(labels)), labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Tournament score rate (win=1, tie=0.5)")
    axis.set_title("Paired live SC2 controller tournament")
    for index, label in enumerate(labels):
        result = controllers[label]
        axis.text(
            index,
            values[index] + errors[1, index] + 0.035,
            f"{result['wins']}-{result['ties']}-{result['losses']}",
            ha="center",
            fontsize=9,
        )
    save(fig, output / "live_controller_tournament.png")


def plot_interventions(payload: dict, output: Path) -> None:
    matrix = np.asarray(payload["effect_matrix_sd"])
    actions = list(payload["actions"])
    outcomes = payload["outcome_names"]
    fig, axis = plt.subplots(figsize=(9.5, 5.2))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        center=0,
        cmap="vlag",
        xticklabels=[name.replace("_", "\n") for name in outcomes],
        yticklabels=actions,
        ax=axis,
    )
    axis.set_title("Randomized macro-action effects (standard deviations vs other actions)")
    axis.set_xlabel("30-second consequence")
    axis.set_ylabel("Assigned macro action")
    save(fig, output / "macro_intervention_effects.png")


def plot_hidden_errors(payload: dict, output: Path) -> None:
    models = payload["models"]
    preferred = [label for label in ("observation", "belief") if label in models]
    if len(preferred) < 2:
        preferred = list(models)[:2]
    feature_sets = [
        {record["feature"] for record in models[label]["worst_hidden_features"]}
        for label in preferred
    ]
    common_features = set.intersection(*feature_sets)
    mappings = {
        label: {
            record["feature"]: record["current_normalized_mae"]
            for record in models[label]["worst_hidden_features"]
        }
        for label in preferred
    }
    feature_union = sorted(
        common_features,
        key=lambda feature: max(mappings[label][feature] for label in preferred),
        reverse=True,
    )[:10]
    values = {}
    for label in preferred:
        values[label] = [mappings[label][feature] for feature in feature_union]
    positions = np.arange(len(feature_union))
    width = 0.8 / len(preferred)
    fig, axis = plt.subplots(figsize=(10, 6.8))
    for index, label in enumerate(preferred):
        offset = (index - (len(preferred) - 1) / 2) * width
        axis.barh(positions + offset, values[label], height=width, label=label)
    axis.set_yticks(positions, [feature.replace("opponent_", "opp ") for feature in feature_union])
    axis.invert_yaxis()
    axis.set_xlabel("MAE / training standard deviation")
    axis.set_title("Held-out hidden-state estimation errors", pad=16)
    axis.legend(loc="lower right")
    save(fig, output / "hidden_state_errors.png")


def main() -> None:
    args = parse_args()
    output = resolve(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    tournament = json.loads(resolve(args.tournament).read_text(encoding="utf-8"))
    diagnostics = json.loads(resolve(args.diagnostics).read_text(encoding="utf-8"))
    interventions = json.loads(resolve(args.interventions).read_text(encoding="utf-8"))
    plot_tournament(tournament, output)
    plot_interventions(interventions, output)
    plot_hidden_errors(diagnostics, output)
    print(f"figures_written directory={output}")


if __name__ == "__main__":
    main()
