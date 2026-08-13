"""Controllers for the information-sensitive hidden-commitment benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sc2_strategy.belief.schema import (
    OBSERVATION_FEATURE_NAMES,
    PRIVILEGED_FEATURE_NAMES,
)

from .schema import (
    CORRECT_COUNTER,
    CommitmentBranch,
    CounterAction,
    branch_advantages,
)


def _feature_map(names: list[str], vector: np.ndarray) -> dict[str, float]:
    return dict(zip(names, np.asarray(vector, dtype=float), strict=True))


def branch_from_privileged(privileged: np.ndarray) -> CommitmentBranch | None:
    """Read the true committed branch from exact opponent state only."""

    values = _feature_map(PRIVILEGED_FEATURE_NAMES, privileged)
    scores = {
        CommitmentBranch.ROACH_RAVAGER: sum(
            values[f"opponent_count_{name}"] for name in ("roach", "ravager")
        ),
        CommitmentBranch.MUTALISK: sum(
            values[f"opponent_count_{name}"]
            for name in ("mutalisk", "corruptor", "broodlord")
        ),
        CommitmentBranch.LING_FLOOD: max(values["opponent_count_zergling"] - 8.0, 0.0),
    }
    branch, score = max(scores.items(), key=lambda item: item[1])
    return branch if score > 0 else None


def branch_from_observation(observation: np.ndarray) -> CommitmentBranch | None:
    """Infer a branch using only currently visible or remembered legal units."""

    values = _feature_map(OBSERVATION_FEATURE_NAMES, observation)

    def seen(*groups: str) -> float:
        return sum(
            values[f"enemy_visible_count_{group}"] + values[f"enemy_snapshot_count_{group}"]
            for group in groups
        )

    scores = {
        CommitmentBranch.ROACH_RAVAGER: seen("roach", "ravager"),
        CommitmentBranch.MUTALISK: seen("mutalisk", "corruptor", "broodlord"),
        CommitmentBranch.LING_FLOOD: max(seen("zergling") - 8.0, 0.0),
    }
    branch, score = max(scores.items(), key=lambda item: item[1])
    return branch if score > 0 else None


class DeterministicExpertController:
    """Matched oracle/legal expert; only its permitted branch detector differs."""

    def __init__(self, information: str):
        if information not in {"privileged", "observation"}:
            raise ValueError(information)
        self.information = information
        self.unknown_decisions = 0

    def reset(self) -> None:
        self.unknown_decisions = 0

    def select(
        self,
        observation: np.ndarray,
        privileged: np.ndarray,
        previous_action: int,
    ) -> tuple[CounterAction, dict]:
        legal_branch = branch_from_observation(observation)
        if self.information == "privileged":
            detected = branch_from_privileged(privileged)
        else:
            # Keep the observation expert's action path free of privileged-state
            # computations. Ground-truth labels remain in the trajectory recorder.
            detected = legal_branch
        if detected is None:
            self.unknown_decisions += 1
            # One explicit information action is allowed. If its transient reveal
            # is not present now, the legal expert falls back to anti-armor rather than
            # accessing a seed, branch label, or privileged state.
            action = (
                CounterAction.SCOUT
                if self.information == "privileged" or self.unknown_decisions <= 1
                else CounterAction.ANTI_ARMOR
            )
        else:
            action = CORRECT_COUNTER[detected]
        return action, {
            "policy": f"deterministic_{self.information}_expert",
            "detected_branch": detected.name.lower() if detected is not None else None,
            "legal_detected_branch": (
                legal_branch.name.lower() if legal_branch is not None else None
            ),
            "unknown_decisions": self.unknown_decisions,
        }


class FixedCounterController:
    """Mechanics control used to estimate each doctrine-by-branch payoff cell."""

    def __init__(self, action: CounterAction):
        if action == CounterAction.SCOUT:
            raise ValueError("SCOUT is not a persistent doctrine")
        self.action = action

    def reset(self) -> None:
        pass

    def select(self, observation, privileged, previous_action):
        true_branch = branch_from_privileged(privileged)
        return self.action, {
            "policy": f"fixed_{self.action.name.lower()}",
            "teacher_branch": true_branch.name.lower() if true_branch is not None else None,
            "teacher_advantages": branch_advantages(true_branch),
        }


class BeliefAdvantageController:
    """Recurrent legal-history controller distilled from privileged advantages."""

    def __init__(
        self,
        artifact_path: Path,
        *,
        device: str = "cpu",
        scout_entropy_bits: float = 1.15,
        max_scouts: int = 1,
    ) -> None:
        import torch

        from .model import load_belief_artifact

        self.torch = torch
        self.model, self.scaler, self.metadata = load_belief_artifact(artifact_path, device=device)
        self.device = device
        self.scout_entropy_bits = scout_entropy_bits
        self.max_scouts = max_scouts
        self.hidden = None
        self.scouts = 0
        self.latest_logits = None
        self.latest_advantages = None

    def reset(self) -> None:
        self.hidden = None
        self.scouts = 0
        self.latest_logits = None
        self.latest_advantages = None

    def observe(self, observation: np.ndarray, previous_action: int) -> None:
        """Recursively consume every legal API observation between decisions."""

        scaled = self.scaler.transform(np.asarray(observation)[None]).astype(np.float32)
        with self.torch.inference_mode():
            logits, advantages, self.hidden = self.model.step(
                self.torch.from_numpy(scaled).to(self.device),
                self.torch.tensor([previous_action], device=self.device),
                self.hidden,
            )
        self.latest_logits = logits
        self.latest_advantages = advantages

    def select(self, observation, _privileged, previous_action):
        # Deliberately do not inspect the privileged vector in an online legal
        # controller. The artifact receives only recursively accumulated legal
        # observations and its own previous actions.
        if self.latest_logits is None or self.latest_advantages is None:
            self.observe(observation, previous_action)
        logits = self.latest_logits
        advantages = self.latest_advantages
        assert logits is not None and advantages is not None
        with self.torch.inference_mode():
            probability = self.torch.softmax(logits, dim=-1)[0].cpu().numpy()
            predicted_advantages = advantages[0].cpu().numpy()
        entropy = float(-(probability * np.log2(np.clip(probability, 1e-8, 1))).sum())
        if self.scouts < self.max_scouts and previous_action < 0:
            action = CounterAction.SCOUT
            self.scouts += 1
        else:
            action = CounterAction(int(np.argmax(predicted_advantages[:3])))
        return action, {
            "policy": "recurrent_advantage_belief",
            "branch_probability": probability.tolist(),
            "predicted_advantages": predicted_advantages.tolist(),
            "belief_entropy_bits": entropy,
            "scouts_used": self.scouts,
        }
