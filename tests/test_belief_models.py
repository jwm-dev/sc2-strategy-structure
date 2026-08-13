from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from sc2_strategy.belief.models import ModelConfig, StrategicQModel


@pytest.mark.parametrize("kind", ["observation", "belief", "oracle"])
def test_matched_q_interfaces(kind: str) -> None:
    config = ModelConfig(kind=kind, observation_dim=11, privileged_dim=13, latent_dim=8)
    model = StrategicQModel(config)
    observation = torch.randn(2, 4, 11)
    privileged = torch.randn(2, 4, 13)
    previous_action = torch.tensor([[-1, 0, 1, 2], [-1, 3, 4, 5]])
    action = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    output = model.forward_sequence(observation, privileged, previous_action, action)
    assert output["q"].shape == (2, 4, 6)
    assert output["latent"].shape == (2, 4, 8)
    assert output["future"].shape == (2, 4, 13)


@pytest.mark.parametrize("kind", ["observation", "belief"])
def test_non_oracle_encoders_cannot_read_privileged_input(kind: str) -> None:
    model = StrategicQModel(ModelConfig(kind=kind, observation_dim=5, privileged_dim=7, latent_dim=8))
    observation = torch.randn(1, 3, 5)
    privileged = torch.randn(1, 3, 7)
    previous_action = torch.tensor([[-1, 0, 1]])
    first = model.encode_sequence(observation, privileged, previous_action)
    second = model.encode_sequence(observation, privileged + 1000, previous_action)
    torch.testing.assert_close(first, second)


def test_oracle_encoder_cannot_read_legal_observation() -> None:
    model = StrategicQModel(ModelConfig(kind="oracle", observation_dim=5, privileged_dim=7, latent_dim=8))
    observation = torch.randn(1, 3, 5)
    privileged = torch.randn(1, 3, 7)
    previous_action = torch.tensor([[-1, 0, 1]])
    first = model.encode_sequence(observation, privileged, previous_action)
    second = model.encode_sequence(observation + 1000, privileged, previous_action)
    torch.testing.assert_close(first, second)
