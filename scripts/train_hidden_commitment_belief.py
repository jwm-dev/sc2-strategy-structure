"""Distill privileged counter-action advantages into one recurrent legal belief."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sc2_strategy.belief.schema import OBSERVATION_FEATURE_NAMES
from sc2_strategy.hidden_commitment.model import (
    ArrayScaler,
    RecurrentAdvantageBelief,
    save_belief_artifact,
)
from sc2_strategy.hidden_commitment.schema import (
    CORRECT_COUNTER,
    CommitmentBranch,
    branch_advantages,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_examples(directory: Path):
    examples = []
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload["transitions"]
        if len(rows) < 2:
            continue
        sequence: list[list[float]] = []
        actions: list[int] = []
        for index, row in enumerate(rows[:2]):
            trace = row.get("legal_history_to_decision", [])
            sequence.extend(trace)
            prior = -1 if index == 0 else int(rows[index - 1]["action"])
            actions.extend([prior] * len(trace))
        branch = CommitmentBranch[payload["metadata"]["branch"].upper()]
        examples.append(
            {
                "path": str(path),
                "seed": int(payload["metadata"]["seed"]),
                "branch": int(branch),
                "action": int(CORRECT_COUNTER[branch]),
                "advantages": branch_advantages(branch),
                "observations": np.asarray(sequence, dtype=np.float32),
                "actions": np.asarray(actions, dtype=np.int64),
            }
        )
    if not examples:
        raise ValueError(f"No two-decision trajectories in {directory}")
    return examples


def batch(examples, scaler, device):
    lengths = torch.tensor([len(item["observations"]) for item in examples], dtype=torch.long)
    max_length = int(lengths.max())
    observations = np.zeros(
        (len(examples), max_length, len(OBSERVATION_FEATURE_NAMES)), dtype=np.float32
    )
    actions = np.full((len(examples), max_length), -1, dtype=np.int64)
    for index, item in enumerate(examples):
        length = len(item["observations"])
        observations[index, :length] = scaler.transform(item["observations"])
        actions[index, :length] = item["actions"]
    return (
        torch.from_numpy(observations).to(device),
        torch.from_numpy(actions).to(device),
        lengths.to(device),
        torch.tensor([item["branch"] for item in examples], device=device),
        torch.tensor([item["action"] for item in examples], device=device),
        torch.tensor(
            [item["advantages"] for item in examples], dtype=torch.float32, device=device
        ),
    )


def accuracy(model, tensors) -> dict[str, float]:
    observation, action_history, lengths, branch, action, advantages = tensors
    model.eval()
    with torch.inference_mode():
        branch_logits, predicted_advantages, _ = model(
            observation, action_history, lengths
        )
    return {
        "branch_accuracy": float((branch_logits.argmax(1) == branch).float().mean()),
        "counter_action_accuracy": float(
            (predicted_advantages[:, :3].argmax(1) == action).float().mean()
        ),
        "advantage_mse": float(nn.functional.mse_loss(predicted_advantages, advantages)),
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    directory = args.input if args.input.is_absolute() else ROOT / args.input
    examples = load_examples(directory)
    # Deterministic stratified last-example validation; live held-out games remain
    # the primary test and use entirely new seeds.
    train, validation = [], []
    for branch in CommitmentBranch:
        group = [item for item in examples if item["branch"] == int(branch)]
        validation.append(group[-1])
        train.extend(group[:-1])
    stacked = np.concatenate([item["observations"] for item in train])
    mean = stacked.mean(axis=0)
    scale = stacked.std(axis=0)
    scale[scale < 1e-6] = 1.0
    scaler = ArrayScaler(mean, scale)
    train_tensors = batch(train, scaler, args.device)
    validation_tensors = batch(validation, scaler, args.device)
    model = RecurrentAdvantageBelief(args.hidden_size).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    best_state = None
    best_validation = -1.0
    for _ in range(args.epochs):
        model.train()
        branch_logits, predicted_advantages, _ = model(*train_tensors[:3])
        loss = (
            nn.functional.cross_entropy(predicted_advantages[:, :3], train_tensors[4])
            + 0.25 * nn.functional.mse_loss(predicted_advantages, train_tensors[5])
            + 0.10 * nn.functional.cross_entropy(branch_logits, train_tensors[3])
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        metrics = accuracy(model, validation_tensors)
        score = metrics["counter_action_accuracy"] - 0.01 * metrics["advantage_mse"]
        if score > best_validation:
            best_validation = score
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    train_metrics = accuracy(model, train_tensors)
    validation_metrics = accuracy(model, validation_tensors)
    output = args.output if args.output.is_absolute() else ROOT / args.output
    metadata = {
        "seed": args.seed,
        "epochs": args.epochs,
        "hidden_size": args.hidden_size,
        "training_games": len(train),
        "validation_games": len(validation),
        "training_seeds": [item["seed"] for item in train],
        "validation_seeds": [item["seed"] for item in validation],
        "train": train_metrics,
        "validation": validation_metrics,
        "objective": "privileged counter-action advantage distillation",
        "branch_prediction_role": "diagnostic auxiliary",
    }
    save_belief_artifact(output, model, scaler, metadata)
    diagnostics = output.with_suffix(".json")
    diagnostics.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"artifact_written path={output}")


if __name__ == "__main__":
    main()
