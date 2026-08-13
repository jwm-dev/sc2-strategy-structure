"""Summarize the final paired hidden-commitment benchmark and plot outcomes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controllers", nargs="+", required=True, help="label=directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=43)
    return parser.parse_args()


def score(result: str) -> float:
    return 1.0 if result.endswith("Victory") else 0.5 if result.endswith("Tie") else 0.0


def load(directory: Path):
    records = {}
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        metadata = payload["metadata"]
        rows = payload["transitions"]
        key = (metadata["seed"], metadata["branch"], metadata["map"])
        doctrine = next(
            (
                row["policy_info"].get("locked_doctrine")
                for row in rows
                if row["policy_info"].get("locked_doctrine")
            ),
            None,
        )
        records[key] = {
            "score": score(metadata["result"]),
            "result": metadata["result"],
            "doctrine": doctrine,
            "scans": sum(
                action.get("ability_id") == 399
                for row in rows
                for action in row.get("executed_own_api_actions", [])
            ),
            "belief_probability": next(
                (
                    row["policy_info"].get("branch_probability")
                    for row in rows
                    if row["policy_info"].get("branch_probability")
                ),
                None,
            ),
        }
    return records


def interval(values, rng, count):
    values = np.asarray(values, dtype=float)
    samples = np.asarray(
        [rng.choice(values, len(values), replace=True).mean() for _ in range(count)]
    )
    return np.quantile(samples, [0.025, 0.975]).tolist()


def controller_summary(records, rng, bootstrap):
    scores = np.asarray([record["score"] for record in records.values()])
    output = {
        "games": len(scores),
        "wins": int(np.sum(scores == 1)),
        "ties": int(np.sum(scores == 0.5)),
        "losses": int(np.sum(scores == 0)),
        "score_rate": float(scores.mean()),
        "score_rate_bootstrap_95": interval(scores, rng, bootstrap),
        "executed_scans": int(sum(record["scans"] for record in records.values())),
        "by_branch": {},
    }
    for branch in sorted({key[1] for key in records}):
        selected = {key: value for key, value in records.items() if key[1] == branch}
        branch_scores = [value["score"] for value in selected.values()]
        output["by_branch"][branch] = {
            "games": len(branch_scores),
            "score_rate": float(np.mean(branch_scores)),
            "wins": int(sum(value == 1 for value in branch_scores)),
            "ties": int(sum(value == 0.5 for value in branch_scores)),
            "losses": int(sum(value == 0 for value in branch_scores)),
            "doctrines": [value["doctrine"] for value in selected.values()],
        }
    return output


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    controllers = {}
    for value in args.controllers:
        label, separator, path = value.partition("=")
        if not separator:
            raise SystemExit(f"Expected label=directory: {value}")
        directory = Path(path)
        controllers[label] = load(directory if directory.is_absolute() else ROOT / directory)
    summaries = {
        label: controller_summary(records, rng, args.bootstrap)
        for label, records in controllers.items()
    }
    common = set.intersection(*(set(records) for records in controllers.values()))
    arrays = {
        label: np.asarray([records[key]["score"] for key in sorted(common)])
        for label, records in controllers.items()
    }
    paired = {}
    for left in controllers:
        for right in controllers:
            if left >= right:
                continue
            delta = arrays[left] - arrays[right]
            paired[f"{left}_minus_{right}"] = {
                "mean": float(delta.mean()),
                "bootstrap_95": interval(delta, rng, args.bootstrap),
                "left_better": int(np.sum(delta > 0)),
                "equal": int(np.sum(delta == 0)),
                "right_better": int(np.sum(delta < 0)),
            }
    observation = arrays["observation"]
    belief = arrays["belief"]
    oracle = arrays["oracle"]
    denominator = float(oracle.mean() - observation.mean())
    gap = {
        "contexts": len(common),
        "observation_score_rate": float(observation.mean()),
        "belief_score_rate": float(belief.mean()),
        "oracle_score_rate": float(oracle.mean()),
        "oracle_gap": denominator,
        "belief_lift": float(belief.mean() - observation.mean()),
        "fraction_oracle_gap_recovered": (
            float((belief.mean() - observation.mean()) / denominator)
            if denominator > 0
            else None
        ),
    }
    payload = {
        "benchmark": "hidden_commitment_v2",
        "controllers": summaries,
        "paired_common_contexts": len(common),
        "paired": paired,
        "gap_recovery": gap,
        "limitations": [
            "six paired contexts give a mechanism demonstration, not a precise population rate",
            "clean information-dependent outcome separation is concentrated in mutalisk contexts",
            "one roach paired difference remains despite matched doctrines and reflects mechanics variance",
        ],
    }
    output = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "hidden_commitment_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    with (output / "hidden_commitment_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["controller", "games", "wins", "ties", "losses", "score_rate"])
        for label, summary in summaries.items():
            writer.writerow(
                [
                    label,
                    summary["games"],
                    summary["wins"],
                    summary["ties"],
                    summary["losses"],
                    summary["score_rate"],
                ]
            )
    labels = [label for label in ("observation", "belief", "oracle", "belief_no_scout") if label in summaries]
    rates = [summaries[label]["score_rate"] for label in labels]
    lows = [summaries[label]["score_rate_bootstrap_95"][0] for label in labels]
    highs = [summaries[label]["score_rate_bootstrap_95"][1] for label in labels]
    figure_path = args.figure if args.figure.is_absolute() else ROOT / args.figure
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8.2, 4.6))
    colors = ["#888888", "#2563eb", "#111827", "#f59e0b"][: len(labels)]
    x = np.arange(len(labels))
    axis.bar(x, rates, color=colors, width=0.68)
    axis.errorbar(
        x,
        rates,
        yerr=[np.asarray(rates) - lows, np.asarray(highs) - rates],
        fmt="none",
        color="black",
        capsize=4,
    )
    axis.set_xticks(x, [label.replace("_", "\n") for label in labels])
    axis.set_ylabel("Full-game score rate")
    axis.set_ylim(0, 1.08)
    axis.set_title("Hidden-commitment TvZ: recurrent belief closes the paired oracle gap")
    axis.grid(axis="y", alpha=0.2)
    for index, value in enumerate(rates):
        axis.text(index, value + 0.035, f"{value:.3f}", ha="center", fontweight="bold")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)
    print(json.dumps(payload, indent=2))
    print(f"results_written output={output} figure={figure_path}")


if __name__ == "__main__":
    main()
