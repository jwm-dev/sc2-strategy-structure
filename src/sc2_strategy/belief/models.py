"""Matched Q architectures for observation, recurrent belief, and oracle controllers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .schema import MACRO_ACTIONS, OPPONENT_COMMITMENT_NAMES

ControllerKind = Literal["observation", "belief", "oracle"]


@dataclass
class ModelConfig:
    kind: ControllerKind
    observation_dim: int
    privileged_dim: int
    latent_dim: int = 128
    action_count: int = len(MACRO_ACTIONS)
    opponent_commitment_dim: int = len(OPPONENT_COMMITMENT_NAMES)


@dataclass
class FeatureScaler:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> FeatureScaler:
        mean = np.nanmean(values, axis=0).astype(np.float32)
        scale = np.nanstd(values, axis=0).astype(np.float32)
        scale[scale < 1e-5] = 1.0
        return cls(mean=mean, scale=scale)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return np.clip((values - self.mean) / self.scale, -10.0, 10.0).astype(np.float32)

    def state_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_state_dict(cls, values: dict[str, list[float]]) -> FeatureScaler:
        return cls(
            mean=np.asarray(values["mean"], dtype=np.float32),
            scale=np.asarray(values["scale"], dtype=np.float32),
        )


class FeedForwardEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class BeliefEncoder(nn.Module):
    def __init__(self, observation_dim: int, action_count: int, latent_dim: int):
        super().__init__()
        self.action_count = action_count
        self.input = nn.Sequential(
            nn.Linear(observation_dim + action_count, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(latent_dim, latent_dim, batch_first=True)

    def forward(
        self,
        observations: torch.Tensor,
        previous_actions: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        one_hot = F.one_hot(
            previous_actions.clamp(min=0), num_classes=self.action_count
        ).float()
        one_hot = one_hot * previous_actions.ge(0).unsqueeze(-1)
        inputs = self.input(torch.cat([observations, one_hot], dim=-1))
        return self.gru(inputs, hidden)


class QHead(nn.Module):
    """Identical downstream action-value machinery for all representations."""

    def __init__(self, latent_dim: int, action_count: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, action_count),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.network(latent)


class StrategicQModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        if config.kind == "belief":
            self.encoder: nn.Module = BeliefEncoder(
                config.observation_dim, config.action_count, config.latent_dim
            )
        elif config.kind == "oracle":
            self.encoder = FeedForwardEncoder(config.privileged_dim, config.latent_dim)
        else:
            self.encoder = FeedForwardEncoder(config.observation_dim, config.latent_dim)
        self.q_head = QHead(config.latent_dim, config.action_count)
        self.privileged_head = nn.Linear(config.latent_dim, config.privileged_dim)
        self.future_head = nn.Sequential(
            nn.Linear(config.latent_dim + config.action_count, config.latent_dim),
            nn.SiLU(),
            nn.Linear(config.latent_dim, config.privileged_dim),
        )
        self.opponent_head = nn.Linear(config.latent_dim, config.opponent_commitment_dim)
        self.value_head = nn.Linear(config.latent_dim, 1)

    def encode_sequence(
        self,
        observations: torch.Tensor,
        privileged: torch.Tensor,
        previous_actions: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.kind == "belief":
            latent, _ = self.encoder(observations, previous_actions)
            return latent
        source = privileged if self.config.kind == "oracle" else observations
        shape = source.shape
        return self.encoder(source.reshape(-1, shape[-1])).reshape(
            shape[0], shape[1], self.config.latent_dim
        )

    def forward_sequence(
        self,
        observations: torch.Tensor,
        privileged: torch.Tensor,
        previous_actions: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        latent = self.encode_sequence(observations, privileged, previous_actions)
        action_one_hot = F.one_hot(actions.clamp(min=0), self.config.action_count).float()
        return {
            "latent": latent,
            "q": self.q_head(latent),
            "privileged": self.privileged_head(latent),
            "future": self.future_head(torch.cat([latent, action_one_hot], dim=-1)),
            "opponent": self.opponent_head(latent),
            "value": self.value_head(latent).squeeze(-1),
        }

    def step(
        self,
        observation: torch.Tensor,
        privileged: torch.Tensor,
        previous_action: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.config.kind == "belief":
            latent_seq, next_hidden = self.encoder(
                observation[:, None], previous_action[:, None], hidden
            )
            latent = latent_seq[:, 0]
        else:
            source = privileged if self.config.kind == "oracle" else observation
            latent = self.encoder(source)
            next_hidden = None
        return self.q_head(latent), latent, next_hidden


def save_artifact(
    path: Path,
    model: StrategicQModel,
    observation_scaler: FeatureScaler,
    privileged_scaler: FeatureScaler,
    metadata: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": asdict(model.config),
            "model": model.state_dict(),
            "observation_scaler": observation_scaler.state_dict(),
            "privileged_scaler": privileged_scaler.state_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_artifact(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[StrategicQModel, FeatureScaler, FeatureScaler, dict]:
    artifact = torch.load(path, map_location=device, weights_only=False)
    model = StrategicQModel(ModelConfig(**artifact["config"]))
    model.load_state_dict(artifact["model"])
    model.to(device).eval()
    return (
        model,
        FeatureScaler.from_state_dict(artifact["observation_scaler"]),
        FeatureScaler.from_state_dict(artifact["privileged_scaler"]),
        artifact.get("metadata", {}),
    )
