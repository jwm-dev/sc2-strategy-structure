"""Offline fitted-Q training on randomized live-game macro interventions."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .dataset import GameSequence
from .models import FeatureScaler, ModelConfig, StrategicQModel, save_artifact
from .schema import OBSERVATION_FEATURE_NAMES, PRIVILEGED_FEATURE_NAMES

HIDDEN_TEACHER_INDICES = tuple(
    index
    for index, name in enumerate(PRIVILEGED_FEATURE_NAMES)
    if name.startswith("opponent_")
    or name
    in {
        "army_centroid_distance",
        "enemy_army_to_own_main",
        "army_value_advantage",
        "worker_advantage",
        "base_advantage",
    }
)


@dataclass
class TrainingConfig:
    kind: str
    latent_dim: int = 128
    epochs: int = 300
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    gamma: float = 0.97
    target_update_epochs: int = 10
    q_weight: float = 1.0
    return_q_weight: float = 0.5
    privileged_weight: float = 0.08
    future_weight: float = 0.12
    opponent_weight: float = 0.05
    value_weight: float = 0.05
    gradient_clip: float = 5.0
    drop_action_history: bool = False
    seed: int = 0


def fit_scalers(games: list[GameSequence]) -> tuple[FeatureScaler, FeatureScaler]:
    observations = np.concatenate(
        [np.concatenate([game.observation, game.next_observation[-1:]]) for game in games]
    )
    privileged = np.concatenate(
        [np.concatenate([game.privileged, game.next_privileged[-1:]]) for game in games]
    )
    return FeatureScaler.fit(observations), FeatureScaler.fit(privileged)


def _discounted_returns(reward: np.ndarray, gamma: float) -> np.ndarray:
    output = np.zeros_like(reward)
    running = 0.0
    for index in range(len(reward) - 1, -1, -1):
        running = float(reward[index]) + gamma * running
        output[index] = running
    return output


def collate_games(
    games: list[GameSequence],
    observation_scaler: FeatureScaler,
    privileged_scaler: FeatureScaler,
    gamma: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    batch = len(games)
    length = max(game.length for game in games)
    obs_dim = len(OBSERVATION_FEATURE_NAMES)
    priv_dim = len(PRIVILEGED_FEATURE_NAMES)
    commitment_dim = games[0].opponent_commitment.shape[1]
    observation = np.zeros((batch, length, obs_dim), dtype=np.float32)
    privileged = np.zeros((batch, length, priv_dim), dtype=np.float32)
    next_privileged = np.zeros_like(privileged)
    previous_action = np.full((batch, length), -1, dtype=np.int64)
    action = np.zeros((batch, length), dtype=np.int64)
    reward = np.zeros((batch, length), dtype=np.float32)
    terminal = np.ones((batch, length), dtype=bool)
    commitment = np.zeros((batch, length, commitment_dim), dtype=np.float32)
    returns = np.zeros((batch, length), dtype=np.float32)
    mask = np.zeros((batch, length), dtype=bool)

    for batch_index, game in enumerate(games):
        count = game.length
        observation[batch_index, :count] = observation_scaler.transform(game.observation)
        privileged[batch_index, :count] = privileged_scaler.transform(game.privileged)
        next_privileged[batch_index, :count] = privileged_scaler.transform(game.next_privileged)
        previous_action[batch_index, :count] = game.previous_action
        action[batch_index, :count] = game.action
        reward[batch_index, :count] = game.reward
        terminal[batch_index, :count] = game.terminal
        commitment[batch_index, :count] = game.opponent_commitment
        returns[batch_index, :count] = _discounted_returns(game.reward, gamma)
        mask[batch_index, :count] = True

    def tensor(values: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(values).to(device)

    return {
        "observation": tensor(observation),
        "privileged": tensor(privileged),
        "next_privileged": tensor(next_privileged),
        "previous_action": tensor(previous_action),
        "action": tensor(action),
        "reward": tensor(reward),
        "terminal": tensor(terminal),
        "commitment": tensor(commitment),
        "returns": tensor(returns),
        "mask": tensor(mask),
    }


def _losses(
    model: StrategicQModel,
    target: StrategicQModel,
    batch: dict[str, torch.Tensor],
    config: TrainingConfig,
) -> dict[str, torch.Tensor]:
    outputs = model.forward_sequence(
        batch["observation"],
        batch["privileged"],
        batch["previous_action"],
        batch["action"],
    )
    with torch.no_grad():
        target_outputs = target.forward_sequence(
            batch["observation"],
            batch["privileged"],
            batch["previous_action"],
            batch["action"],
        )
        next_q = torch.zeros_like(batch["reward"])
        next_q[:, :-1] = target_outputs["q"][:, 1:].amax(dim=-1)
        td_target = batch["reward"] + config.gamma * (~batch["terminal"]).float() * next_q

    mask = batch["mask"]
    selected_q = outputs["q"].gather(-1, batch["action"].unsqueeze(-1)).squeeze(-1)
    hidden_indices = torch.as_tensor(HIDDEN_TEACHER_INDICES, device=selected_q.device)
    losses = {
        "q": F.smooth_l1_loss(selected_q[mask], td_target[mask]),
        # Current macro actions were assigned uniformly at random, so this is a
        # direct Monte-Carlo target for a one-step policy improvement over that
        # behavior policy. Mixing it with fitted-Q targets reduces bootstrap-only
        # instability in the intentionally modest live-game dataset.
        "return_q": F.smooth_l1_loss(selected_q[mask], batch["returns"][mask]),
        "privileged": F.smooth_l1_loss(
            outputs["privileged"][mask].index_select(-1, hidden_indices),
            batch["privileged"][mask].index_select(-1, hidden_indices),
        ),
        "future": F.smooth_l1_loss(
            outputs["future"][mask], batch["next_privileged"][mask]
        ),
        "opponent": F.binary_cross_entropy_with_logits(
            outputs["opponent"][mask], batch["commitment"][mask]
        ),
        "value": F.smooth_l1_loss(outputs["value"][mask], batch["returns"][mask]),
    }
    losses["total"] = (
        config.q_weight * losses["q"]
        + config.return_q_weight * losses["return_q"]
        + config.privileged_weight * losses["privileged"]
        + config.future_weight * losses["future"]
        + config.opponent_weight * losses["opponent"]
        + config.value_weight * losses["value"]
    )
    with torch.no_grad():
        losses["td_rmse"] = torch.sqrt(F.mse_loss(selected_q[mask], td_target[mask]))
    return losses


def evaluate(
    model: StrategicQModel,
    target: StrategicQModel,
    games: list[GameSequence],
    observation_scaler: FeatureScaler,
    privileged_scaler: FeatureScaler,
    config: TrainingConfig,
    device: torch.device,
) -> dict:
    model.eval()
    batch = collate_games(games, observation_scaler, privileged_scaler, config.gamma, device)
    if config.drop_action_history:
        batch["previous_action"].fill_(-1)
    with torch.inference_mode():
        losses = _losses(model, target, batch, config)
        outputs = model.forward_sequence(
            batch["observation"],
            batch["privileged"],
            batch["previous_action"],
            batch["action"],
        )
        selected = outputs["q"].argmax(dim=-1)[batch["mask"]]
        action_counts = torch.bincount(selected, minlength=model.config.action_count).cpu().tolist()
    return {
        **{name: float(value.cpu()) for name, value in losses.items()},
        "greedy_action_counts": action_counts,
    }


def train_model(
    train_games: list[GameSequence],
    validation_games: list[GameSequence],
    config: TrainingConfig,
    output_path: Path,
    device_name: str = "cuda",
) -> dict:
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    device = torch.device(device_name if device_name != "cuda" or torch.cuda.is_available() else "cpu")
    observation_scaler, privileged_scaler = fit_scalers(train_games)
    model_config = ModelConfig(
        kind=config.kind,
        observation_dim=len(OBSERVATION_FEATURE_NAMES),
        privileged_dim=len(PRIVILEGED_FEATURE_NAMES),
        latent_dim=config.latent_dim,
    )
    model = StrategicQModel(model_config).to(device)
    target = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    train_batch = collate_games(
        train_games, observation_scaler, privileged_scaler, config.gamma, device
    )
    if config.drop_action_history:
        train_batch["previous_action"].fill_(-1)
    history = []
    best_validation = float("inf")
    best_state = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = _losses(model, target, train_batch, config)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimizer.step()
        if epoch % config.target_update_epochs == 0:
            target.load_state_dict(model.state_dict())

        if epoch == 1 or epoch % 10 == 0 or epoch == config.epochs:
            validation = evaluate(
                model,
                target,
                validation_games,
                observation_scaler,
                privileged_scaler,
                config,
                device,
            )
            train_values = {name: float(value.detach().cpu()) for name, value in losses.items()}
            record = {"epoch": epoch, "train": train_values, "validation": validation}
            history.append(record)
            print(json.dumps(record), flush=True)
            if validation["total"] < best_validation:
                best_validation = validation["total"]
                best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    target.load_state_dict(model.state_dict())
    final_validation = evaluate(
        model,
        target,
        validation_games,
        observation_scaler,
        privileged_scaler,
        config,
        device,
    )
    metadata = {
        "training_config": asdict(config),
        "device": str(device),
        "torch_version": torch.__version__,
        "train_game_ids": [game.game_id for game in train_games],
        "validation_game_ids": [game.game_id for game in validation_games],
        "final_validation": final_validation,
        "history": history,
    }
    save_artifact(output_path, model, observation_scaler, privileged_scaler, metadata)
    return metadata
