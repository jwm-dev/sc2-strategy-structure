"""One fixed recurrent model for privileged advantage distillation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from sc2_strategy.belief.schema import OBSERVATION_FEATURE_NAMES

from .schema import COUNTER_ACTIONS, CommitmentBranch


@dataclass
class ArrayScaler:
    mean: np.ndarray
    scale: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.scale).astype(np.float32)


class RecurrentAdvantageBelief(nn.Module):
    """GRU over every legal API observation and the last macro action."""

    def __init__(self, hidden_size: int = 64) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.action_embedding = nn.Embedding(len(COUNTER_ACTIONS) + 1, 8)
        self.gru = nn.GRU(len(OBSERVATION_FEATURE_NAMES) + 8, hidden_size, batch_first=True)
        self.advantage_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, len(COUNTER_ACTIONS)),
        )
        self.branch_head = nn.Linear(hidden_size, len(CommitmentBranch))

    def forward(self, observation, previous_action, lengths=None):
        action_index = previous_action.clamp(min=-1) + 1
        inputs = torch.cat((observation, self.action_embedding(action_index)), dim=-1)
        if lengths is not None:
            inputs = nn.utils.rnn.pack_padded_sequence(
                inputs,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
        _, hidden = self.gru(inputs)
        latent = hidden[-1]
        return self.branch_head(latent), self.advantage_head(latent), hidden

    def step(self, observation, previous_action, hidden=None):
        action_index = previous_action.clamp(min=-1) + 1
        inputs = torch.cat((observation, self.action_embedding(action_index)), dim=-1)
        output, hidden = self.gru(inputs[:, None], hidden)
        latent = output[:, -1]
        return self.branch_head(latent), self.advantage_head(latent), hidden


def save_belief_artifact(
    path: Path,
    model: RecurrentAdvantageBelief,
    scaler: ArrayScaler,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": "hidden_commitment_belief_v1",
            "hidden_size": model.hidden_size,
            "state_dict": model.state_dict(),
            "observation_mean": scaler.mean.tolist(),
            "observation_scale": scaler.scale.tolist(),
            "metadata": metadata,
        },
        path,
    )


def load_belief_artifact(path: Path, device: str = "cpu"):
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format") != "hidden_commitment_belief_v1":
        raise ValueError(f"Unsupported artifact: {payload.get('format')}")
    model = RecurrentAdvantageBelief(hidden_size=int(payload["hidden_size"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    scaler = ArrayScaler(
        np.asarray(payload["observation_mean"], dtype=np.float32),
        np.asarray(payload["observation_scale"], dtype=np.float32),
    )
    return model, scaler, payload.get("metadata", {})
