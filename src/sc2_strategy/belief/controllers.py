"""Online macro controllers sharing one action-value head interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .schema import MACRO_ACTIONS, MacroAction


class Controller(ABC):
    def reset(self) -> None:
        pass

    @abstractmethod
    def select(
        self,
        observation: np.ndarray,
        privileged: np.ndarray,
        previous_action: int,
    ) -> tuple[MacroAction, dict]:
        raise NotImplementedError


class RandomController(Controller):
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def select(
        self,
        observation: np.ndarray,
        privileged: np.ndarray,
        previous_action: int,
    ) -> tuple[MacroAction, dict]:
        action = MacroAction(int(self.rng.integers(len(MACRO_ACTIONS))))
        return action, {"policy": "uniform_random", "probability": 1 / len(MACRO_ACTIONS)}


class CyclicController(Controller):
    """Deterministic plumbing control used only for integration tests."""

    def __init__(self, offset: int = 0):
        self.index = offset

    def reset(self) -> None:
        self.index = 0

    def select(
        self,
        observation: np.ndarray,
        privileged: np.ndarray,
        previous_action: int,
    ) -> tuple[MacroAction, dict]:
        action = MacroAction(self.index % len(MACRO_ACTIONS))
        self.index += 1
        return action, {"policy": "cyclic"}


class ModelController(Controller):
    def __init__(
        self,
        artifact_path: Path,
        seed: int = 0,
        epsilon: float = 0.0,
        device: str = "cpu",
    ):
        import torch

        from .models import load_artifact

        self.torch = torch
        self.model, self.observation_scaler, self.privileged_scaler, self.metadata = (
            load_artifact(artifact_path, device)
        )
        self.device = device
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.hidden = None
        self.drop_action_history = bool(
            self.metadata.get("training_config", {}).get("drop_action_history", False)
        )

    def reset(self) -> None:
        self.hidden = None

    def select(
        self,
        observation: np.ndarray,
        privileged: np.ndarray,
        previous_action: int,
    ) -> tuple[MacroAction, dict]:
        obs = self.observation_scaler.transform(observation[None])
        priv = self.privileged_scaler.transform(privileged[None])
        with self.torch.inference_mode():
            model_previous_action = -1 if self.drop_action_history else previous_action
            q_values, latent, self.hidden = self.model.step(
                self.torch.from_numpy(obs).to(self.device),
                self.torch.from_numpy(priv).to(self.device),
                self.torch.tensor([model_previous_action], device=self.device),
                self.hidden,
            )
            opponent_probability = self.torch.sigmoid(self.model.opponent_head(latent))
        q = q_values[0].cpu().numpy()
        if self.rng.random() < self.epsilon:
            selected = int(self.rng.integers(len(MACRO_ACTIONS)))
            exploratory = True
        else:
            selected = int(np.argmax(q))
            exploratory = False
        return MacroAction(selected), {
            "policy": self.model.config.kind,
            "q_values": q.tolist(),
            "latent": latent[0].cpu().numpy().tolist(),
            "opponent_commitment_probability": opponent_probability[0].cpu().numpy().tolist(),
            "q_margin": float(np.sort(q)[-1] - np.sort(q)[-2]),
            "exploratory": exploratory,
        }
