import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from sc2_strategy.temporal import categorize_commitments, causal_hmm_probabilities


def test_commitment_categories_use_direct_events() -> None:
    rows = pd.DataFrame(
        [
            ("start", "CommandCenter", "Terran"),
            ("start", "Barracks", "Terran"),
            ("born", "Marine", "Terran"),
            ("start", "Stargate", "Protoss"),
            ("start", "Carrier", "Protoss"),
            ("upgrade", "Stimpack", "Terran"),
            ("done", "Barracks", "Terran"),
        ],
        columns=["kind", "item", "race"],
    )
    categorized = categorize_commitments(rows)
    assert categorized.category.tolist() == [
        "expansion",
        "ground_production",
        "core_army",
        "air_production",
        "air_army",
        "upgrade",
    ]


def test_hmm_filter_is_causal() -> None:
    model = GaussianHMM(n_components=2, covariance_type="diag")
    model.n_features = 1
    model.startprob_ = np.array([0.6, 0.4])
    model.transmat_ = np.array([[0.9, 0.1], [0.2, 0.8]])
    model.means_ = np.array([[0.0], [3.0]])
    model.covars_ = np.array([[1.0], [1.0]])
    observations = np.array([[0.1], [0.4], [3.2], [3.0]])
    full = causal_hmm_probabilities(model, observations, [4])
    prefix = causal_hmm_probabilities(model, observations[:2], [2])
    np.testing.assert_allclose(full[:2], prefix)
    np.testing.assert_allclose(full.sum(axis=1), 1.0)
