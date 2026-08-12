"""Train matched observation, recurrent-belief, and privileged-oracle Q models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sc2_strategy.belief.dataset import load_directory, stable_split, summarize_games
from sc2_strategy.belief.training import TrainingConfig, train_model

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--kinds", nargs="+", choices=("observation", "belief", "oracle"), default=["observation", "belief", "oracle"]
    )
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-auxiliary", action="store_true")
    parser.add_argument("--drop-action-history", action="store_true")
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    args = parse_args()
    games = load_directory(resolve(args.data_dir))
    train, validation = stable_split(games, args.validation_fraction)
    print(json.dumps({"all": summarize_games(games), "train": summarize_games(train), "validation": summarize_games(validation)}), flush=True)
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for kind in args.kinds:
        config = TrainingConfig(
            kind=kind,
            latent_dim=args.latent_dim,
            epochs=args.epochs,
            seed=args.seed,
            drop_action_history=args.drop_action_history,
        )
        if args.no_auxiliary:
            config.privileged_weight = 0.0
            config.future_weight = 0.0
            config.opponent_weight = 0.0
            config.value_weight = 0.0
        suffix = ("-noaux" if args.no_auxiliary else "") + (
            "-noaction" if args.drop_action_history else ""
        )
        artifact = output_dir / f"{kind}-z{args.latent_dim}{suffix}.pt"
        print(f"training_start kind={kind} artifact={artifact}", flush=True)
        summaries[kind] = train_model(
            train,
            validation,
            config,
            artifact,
            device_name=args.device,
        )
    summary_suffix = ("-noaux" if args.no_auxiliary else "") + (
        "-noaction" if args.drop_action_history else ""
    )
    summary_path = output_dir / f"training-summary-z{args.latent_dim}{summary_suffix}.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"training_complete summary={summary_path}", flush=True)


if __name__ == "__main__":
    main()
