"""Test whether compressed SC2 history is sufficient for prediction and decisions."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

# Prevent nested BLAS/OpenMP oversubscription on the long representation sweeps.
_THREADS = os.environ.get("SC2_ANALYSIS_THREADS", "8")
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_variable] = _THREADS

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sc2_strategy.analysis import load_shards
from sc2_strategy.decision import (
    ACTION_DECISIONS,
    DecisionCodeEncoder,
    PredictiveCodeEncoder,
    binary_macro_actions,
    conditional_entropy_bits,
    decision_outcomes,
    entropy_bits,
    event_action_matrix,
    gaussian_channel_noise,
    joint_history_matrix,
    make_decision_rows,
    own_history_matrix,
    shifted_rows,
    transition_targets,
)
from sc2_strategy.temporal import (
    categorize_commitments,
    causal_hmm_probabilities,
    fit_best_hmm,
    hard_code,
    restore_order,
    sequence_order,
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
CHECKPOINTS = ROOT / "outputs" / "checkpoints" / "decision"
RACES = ("Terran", "Protoss", "Zerg")
CHECKPOINT_VERSION = "v6"
RACE_SEED = {"Terran": 211, "Protoss": 307, "Zerg": 401}


def save_table(frame: pd.DataFrame, name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / name, index=False, float_format="%.6f")


def checkpoint_path(race: str, fold: int, kind: str) -> Path:
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    return CHECKPOINTS / f"{CHECKPOINT_VERSION}_{race.lower()}_fold{fold}_{kind}.csv"


def save_checkpoint(frame: pd.DataFrame, race: str, fold: int, kind: str) -> None:
    destination = checkpoint_path(race, fold, kind)
    partial = destination.with_suffix(".csv.partial")
    frame.to_csv(partial, index=False, float_format="%.9g")
    partial.replace(destination)


def load_checkpoint(race: str, fold: int, kind: str) -> pd.DataFrame | None:
    path = checkpoint_path(race, fold, kind)
    return pd.read_csv(path) if path.exists() else None


@dataclass
class ContextEncoder:
    encoder: OneHotEncoder

    @classmethod
    def fit(cls, rows: pd.DataFrame) -> ContextEncoder:
        columns = ["opponent_race", "map_name", "time_s"]
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(rows[columns])
        return cls(encoder)

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        return self.encoder.transform(rows[["opponent_race", "map_name", "time_s"]])


def decode_targets(
    context_train: np.ndarray,
    context_test: np.ndarray,
    code_train: np.ndarray,
    code_test: np.ndarray,
    action_train: np.ndarray,
    action_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    design_train = np.c_[context_train, action_train, code_train]
    design_test = np.c_[context_test, action_test, code_test]
    y_scaler = StandardScaler().fit(y_train)
    scaled_train = y_scaler.transform(y_train)
    scaled_test = y_scaler.transform(y_test)
    design_scaler = StandardScaler().fit(design_train)
    model = Ridge(alpha=10).fit(design_scaler.transform(design_train), scaled_train)
    prediction = model.predict(design_scaler.transform(design_test))
    target_mse = np.mean(np.square(scaled_test - prediction), axis=0)
    metrics = {
        "r2": float(r2_score(scaled_test, prediction, multioutput="uniform_average")),
        "mean_mse": float(target_mse.mean()),
        "gaussian_nll_bits": float(0.5 * np.mean(np.log2(target_mse + 1e-8))),
    }
    return metrics, scaled_test, prediction


def representation_rows(
    race: str,
    fold: int,
    frame: pd.DataFrame,
    train_index: np.ndarray,
    test_index: np.ndarray,
    context_train: np.ndarray,
    context_test: np.ndarray,
    representations: dict[str, tuple[np.ndarray, np.ndarray, int]],
    joint_actions: dict[int, np.ndarray],
    own_action: np.ndarray,
    transitions: dict[int, np.ndarray],
    outcomes: np.ndarray,
) -> tuple[list[dict], list[dict]]:
    markov_rows: list[dict] = []
    outcome_rows: list[dict] = []
    for model_name, (code_train, code_test, dimensions) in representations.items():
        for horizon, target in transitions.items():
            metrics, _, _ = decode_targets(
                context_train,
                context_test,
                code_train,
                code_test,
                joint_actions[horizon][train_index],
                joint_actions[horizon][test_index],
                target[train_index],
                target[test_index],
            )
            markov_rows.append(
                {
                    "race": race,
                    "fold": fold,
                    "model": model_name,
                    "dimensions": dimensions,
                    "horizon_s": horizon,
                    "n_train": len(train_index),
                    "n_test": len(test_index),
                }
                | metrics
            )
        metrics, _, _ = decode_targets(
            context_train,
            context_test,
            code_train,
            code_test,
            own_action[train_index],
            own_action[test_index],
            outcomes[train_index],
            outcomes[test_index],
        )
        outcome_rows.append(
            {
                "race": race,
                "fold": fold,
                "model": model_name,
                "dimensions": dimensions,
                "n_train": len(train_index),
                "n_test": len(test_index),
            }
            | metrics
        )
    return markov_rows, outcome_rows


@dataclass
class QReference:
    action_index: int
    overlap: np.ndarray
    propensity_auc: float
    prevalence: float
    q0: np.ndarray
    q1: np.ndarray


def _fit_q_predictions(
    context_train: np.ndarray,
    context_test: np.ndarray,
    code_train: np.ndarray,
    code_test: np.ndarray,
    treatment: np.ndarray,
    y_train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    design_train = np.c_[context_train, code_train]
    design_test = np.c_[context_test, code_test]
    predictions = []
    for value in (0.0, 1.0):
        mask = treatment == value
        scaler = StandardScaler().fit(design_train[mask])
        model = Ridge(alpha=10).fit(scaler.transform(design_train[mask]), y_train[mask])
        predictions.append(model.predict(scaler.transform(design_test)))
    return predictions[0], predictions[1]


def build_q_references(
    context_train: np.ndarray,
    context_test: np.ndarray,
    full_train: np.ndarray,
    full_test: np.ndarray,
    actions_train: np.ndarray,
    actions_test: np.ndarray,
    utility_train: np.ndarray,
) -> list[QReference]:
    design_train = np.c_[context_train, full_train]
    design_test = np.c_[context_test, full_test]
    references = []
    for action_index in range(actions_train.shape[1]):
        treatment_train = actions_train[:, action_index]
        treatment_test = actions_test[:, action_index]
        train_counts = np.bincount(treatment_train.astype(int), minlength=2)
        if train_counts.min() < 100 or np.unique(treatment_test).size < 2:
            continue
        scaler = StandardScaler().fit(design_train)
        propensity_model = LogisticRegression(C=0.5, max_iter=400).fit(
            scaler.transform(design_train), treatment_train
        )
        propensity = propensity_model.predict_proba(scaler.transform(design_test))[:, 1]
        overlap = (propensity >= 0.1) & (propensity <= 0.9)
        auc = (
            roc_auc_score(treatment_test, propensity)
            if np.unique(treatment_test).size == 2
            else math.nan
        )
        q0, q1 = _fit_q_predictions(
            context_train,
            context_test,
            full_train,
            full_test,
            treatment_train,
            utility_train,
        )
        references.append(
            QReference(
                action_index=action_index,
                overlap=overlap,
                propensity_auc=float(auc),
                prevalence=float(treatment_test.mean()),
                q0=q0,
                q1=q1,
            )
        )
    return references


def q_fidelity_rows(
    race: str,
    fold: int,
    model_name: str,
    dimensions: int,
    context_train: np.ndarray,
    context_test: np.ndarray,
    code_train: np.ndarray,
    code_test: np.ndarray,
    actions_train: np.ndarray,
    utility_train: np.ndarray,
    references: list[QReference],
) -> list[dict]:
    rows = []
    for reference in references:
        treatment = actions_train[:, reference.action_index]
        q0, q1 = _fit_q_predictions(
            context_train,
            context_test,
            code_train,
            code_test,
            treatment,
            utility_train,
        )
        full_advantage = reference.q1 - reference.q0
        code_advantage = q1 - q0
        mask = reference.overlap
        if mask.sum() < 50:
            correlation = agreement = regret = math.nan
        else:
            correlations = []
            agreements = []
            regrets = []
            for target in range(full_advantage.shape[1]):
                full = full_advantage[mask, target]
                code = code_advantage[mask, target]
                correlations.append(
                    np.corrcoef(full, code)[0, 1]
                    if np.std(full) > 1e-8 and np.std(code) > 1e-8
                    else math.nan
                )
                disagree = np.signbit(full) != np.signbit(code)
                agreements.append(1 - disagree.mean())
                regrets.append(np.mean(np.abs(full) * disagree))
            correlation = float(np.nanmean(correlations))
            agreement = float(np.nanmean(agreements))
            regret = float(np.nanmean(regrets))
        rows.append(
            {
                "race": race,
                "fold": fold,
                "model": model_name,
                "dimensions": dimensions,
                "decision": ACTION_DECISIONS[reference.action_index],
                "prevalence": reference.prevalence,
                "propensity_auc_full_history": reference.propensity_auc,
                "overlap_fraction": float(mask.mean()),
                "overlap_n": int(mask.sum()),
                "q_contrast_correlation": correlation,
                "q_sign_agreement": agreement,
                "q_proxy_regret_sd": regret,
            }
        )
    return rows


def adjacent_pairs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ordered = frame.assign(_row=np.arange(len(frame))).sort_values(
        ["game_id", "player_id", "time_s"]
    )
    same = (
        ordered.game_id.eq(ordered.game_id.shift())
        & ordered.player_id.eq(ordered.player_id.shift())
        & ordered.time_s.sub(ordered.time_s.shift()).eq(30)
    )
    current = ordered.loc[same, "_row"].to_numpy(int)
    previous = ordered["_row"].shift().loc[same].to_numpy(int)
    return previous, current


def one_hot(labels: np.ndarray, states: int) -> np.ndarray:
    output = np.eye(states, dtype=float)[labels.astype(int)]
    return output[:, 1:] if states > 1 else np.empty((len(labels), 0))


def quantize_components(
    train: np.ndarray,
    test: np.ndarray,
    dimensions: int,
    bits: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    train = train[:, :dimensions]
    test = test[:, :dimensions]
    bins = 2**bits
    train_labels = np.zeros_like(train, dtype=np.int16)
    test_labels = np.zeros_like(test, dtype=np.int16)
    train_code = np.zeros_like(train)
    test_code = np.zeros_like(test)
    rate = 0.0
    for dimension in range(dimensions):
        edges = np.unique(np.quantile(train[:, dimension], np.linspace(0, 1, bins + 1)[1:-1]))
        train_label = np.digitize(train[:, dimension], edges)
        test_label = np.digitize(test[:, dimension], edges)
        centers = np.array(
            [
                train[train_label == label, dimension].mean()
                if np.any(train_label == label)
                else 0.0
                for label in range(len(edges) + 1)
            ]
        )
        train_labels[:, dimension] = train_label
        test_labels[:, dimension] = test_label
        train_code[:, dimension] = centers[train_label]
        test_code[:, dimension] = centers[np.minimum(test_label, len(centers) - 1)]
        rate += entropy_bits(train_label)
    return train_code, test_code, train_labels, test_labels, rate, dimensions * bits


def update_rate(labels: np.ndarray, frame: pd.DataFrame, factorized: bool) -> float:
    previous, current = adjacent_pairs(frame)
    if len(current) == 0:
        return math.nan
    symbols = np.asarray(labels)
    if symbols.ndim == 1 or not factorized:
        return conditional_entropy_bits(symbols[current], symbols[previous])
    return float(
        sum(
            conditional_entropy_bits(symbols[current, index], symbols[previous, index])
            for index in range(symbols.shape[1])
        )
    )


def rate_codes(
    train: pd.DataFrame,
    test: pd.DataFrame,
    latent_train: np.ndarray,
    latent_test: np.ndarray,
    seed: int,
) -> list[tuple[dict, np.ndarray, np.ndarray]]:
    scaler = StandardScaler().fit(latent_train)
    train_z = scaler.transform(latent_train)
    test_z = scaler.transform(latent_test)
    output: list[tuple[dict, np.ndarray, np.ndarray]] = []
    dimensions = train_z.shape[1]
    output.append(
        (
            {
                "family": "unquantized_continuous",
                "model": f"continuous_d{dimensions}",
                "rate_bits": math.inf,
                "rate_bound_bits": math.inf,
                "update_rate_bits": math.nan,
            },
            train_z,
            test_z,
        )
    )

    rng = np.random.default_rng(seed)
    for rate in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        noise = gaussian_channel_noise(rate, dimensions)
        train_code = train_z + rng.normal(0, noise, train_z.shape)
        test_code = test_z + rng.normal(0, noise, test_z.shape)
        output.append(
            (
                {
                    "family": "gaussian_continuous",
                    "model": f"gaussian_rate{rate}",
                    "rate_bits": float(rate),
                    "rate_bound_bits": float(rate),
                    "update_rate_bits": math.nan,
                },
                train_code,
                test_code,
            )
        )

    quantizers = (
        (1, 1),
        (2, 1),
        (4, 1),
        (4, 2),
        (8, 1),
        (8, 2),
        (16, 1),
        (16, 2),
        (32, 1),
        (32, 2),
        (64, 1),
        (64, 2),
        (64, 3),
    )
    for dims, bits in quantizers:
        if dims > dimensions:
            continue
        train_code, test_code, _, test_labels, rate, bound = quantize_components(
            train_z, test_z, dims, bits
        )
        output.append(
            (
                {
                    "family": "quantized_continuous",
                    "model": f"quantized_d{dims}_b{bits}",
                    "rate_bits": rate,
                    "rate_bound_bits": float(bound),
                    "update_rate_bits": update_rate(test_labels, test, factorized=True),
                },
                train_code,
                test_code,
            )
        )

    kmeans_cache = {}
    for states in (2, 4, 8, 16, 32, 64, 128):
        model = MiniBatchKMeans(
            n_clusters=states,
            batch_size=2048,
            n_init=5,
            max_iter=200,
            random_state=seed + states,
        ).fit(train_z)
        train_labels = model.labels_
        test_labels = model.predict(test_z)
        kmeans_cache[states] = (model, train_labels, test_labels)
        output.append(
            (
                {
                    "family": "discrete_vq",
                    "model": f"vq_k{states}",
                    "rate_bits": entropy_bits(train_labels),
                    "rate_bound_bits": math.log2(states),
                    "update_rate_bits": update_rate(test_labels, test, factorized=False),
                },
                one_hot(train_labels, states),
                one_hot(test_labels, states),
            )
        )

    train_order, train_lengths = sequence_order(train)
    test_order, test_lengths = sequence_order(test)
    for states in (4, 8, 16, 24):
        model = fit_best_hmm(
            train_z[train_order], train_lengths, states=states, seed=seed + 3 * states, restarts=1
        )
        train_probability = restore_order(
            causal_hmm_probabilities(model, train_z[train_order], train_lengths), train_order
        )
        test_probability = restore_order(
            causal_hmm_probabilities(model, test_z[test_order], test_lengths), test_order
        )
        train_labels = train_probability.argmax(axis=1)
        test_labels = test_probability.argmax(axis=1)
        output.append(
            (
                {
                    "family": "discrete_hmm",
                    "model": f"hmm_k{states}",
                    "rate_bits": entropy_bits(train_labels),
                    "rate_bound_bits": math.log2(states),
                    "update_rate_bits": update_rate(test_labels, test, factorized=False),
                },
                hard_code(train_probability),
                hard_code(test_probability),
            )
        )

    hybrid_specs = (
        (4, 4, 1),
        (4, 8, 1),
        (8, 4, 1),
        (8, 8, 1),
        (8, 8, 2),
        (16, 8, 1),
        (8, 16, 2),
        (8, 32, 2),
        (8, 32, 3),
    )
    for states, residual_dims, bits in hybrid_specs:
        model, train_labels, test_labels = kmeans_cache[states]
        residual_train = train_z - model.cluster_centers_[train_labels]
        residual_test = test_z - model.cluster_centers_[test_labels]
        residual_pca = PCA(n_components=residual_dims, random_state=seed + states).fit(
            residual_train
        )
        residual_train = residual_pca.transform(residual_train)
        residual_test = residual_pca.transform(residual_test)
        q_train, q_test, _, q_test_labels, residual_rate, residual_bound = quantize_components(
            residual_train, residual_test, residual_dims, bits
        )
        combined_test_labels = np.c_[test_labels, q_test_labels]
        output.append(
            (
                {
                    "family": "hybrid_vq_residual",
                    "model": f"hybrid_k{states}_d{residual_dims}_b{bits}",
                    "rate_bits": entropy_bits(train_labels) + residual_rate,
                    "rate_bound_bits": math.log2(states) + residual_bound,
                    "update_rate_bits": update_rate(
                        combined_test_labels, test, factorized=True
                    ),
                },
                np.c_[one_hot(train_labels, states), q_train],
                np.c_[one_hot(test_labels, states), q_test],
            )
        )
    return output


def rate_distortion_rows(
    race: str,
    fold: int,
    train: pd.DataFrame,
    test: pd.DataFrame,
    context_train: np.ndarray,
    context_test: np.ndarray,
    latent_train: np.ndarray,
    latent_test: np.ndarray,
    joint_action_train: np.ndarray,
    joint_action_test: np.ndarray,
    own_action_train: np.ndarray,
    own_action_test: np.ndarray,
    transition_train: np.ndarray,
    transition_test: np.ndarray,
    outcomes_train: np.ndarray,
    outcomes_test: np.ndarray,
    binary_train: np.ndarray,
    utility_train: np.ndarray,
    references: list[QReference],
) -> list[dict]:
    rows = []
    for metadata, code_train, code_test in rate_codes(
        train, test, latent_train, latent_test, seed=RACE_SEED[race] + fold
    ):
        transition_metrics, _, _ = decode_targets(
            context_train,
            context_test,
            code_train,
            code_test,
            joint_action_train,
            joint_action_test,
            transition_train,
            transition_test,
        )
        decision_metrics, _, _ = decode_targets(
            context_train,
            context_test,
            code_train,
            code_test,
            own_action_train,
            own_action_test,
            outcomes_train,
            outcomes_test,
        )
        q_rows = q_fidelity_rows(
            race,
            fold,
            metadata["model"],
            code_train.shape[1],
            context_train,
            context_test,
            code_train,
            code_test,
            binary_train,
            utility_train,
            references,
        )
        rows.append(
            {
                "race": race,
                "fold": fold,
                "dimensions": code_train.shape[1],
            }
            | metadata
            | {
                "transition_r2": transition_metrics["r2"],
                "transition_nll_bits": transition_metrics["gaussian_nll_bits"],
                "decision_r2": decision_metrics["r2"],
                "decision_nll_bits": decision_metrics["gaussian_nll_bits"],
                "q_sign_agreement": float(np.nanmean([row["q_sign_agreement"] for row in q_rows])),
                "q_proxy_regret_sd": float(np.nanmean([row["q_proxy_regret_sd"] for row in q_rows])),
            }
        )
    return rows


def recursive_rows(
    race: str,
    fold: int,
    frame: pd.DataFrame,
    train_index: np.ndarray,
    test_index: np.ndarray,
    context_encoder: ContextEncoder,
    encoder: DecisionCodeEncoder,
    joint_history: np.ndarray,
    shifted: dict[int, tuple[pd.DataFrame, np.ndarray]],
) -> list[dict]:
    times = frame.time_s.to_numpy(int)
    latent = encoder.transform(joint_history, times)
    full = encoder.scaled_history(joint_history, times)
    shifted_latent = {
        offset: encoder.transform(matrix, shifted_frame.time_s.to_numpy(int))
        for offset, (shifted_frame, matrix) in shifted.items()
    }
    contexts = {0: context_encoder.transform(frame)} | {
        offset: context_encoder.transform(shifted_frame)
        for offset, (shifted_frame, _) in shifted.items()
    }
    actions = {}
    for offset, source in ((0, frame),) + tuple(
        (offset, shifted[offset][0]) for offset in (30, 60, 90)
    ):
        own, _ = event_action_matrix(source, "own_action30")
        opp, _ = event_action_matrix(source, "opp_action30")
        actions[offset] = np.c_[own, opp]
    output = []
    for dimensions in (4, 8, 16, 32, 64):
        if dimensions > latent.shape[1]:
            continue
        y_scaler = StandardScaler().fit(shifted_latent[30][train_index, :dimensions])
        design_train = np.c_[
            contexts[0][train_index], actions[0][train_index], latent[train_index, :dimensions]
        ]
        design_scaler = StandardScaler().fit(design_train)
        updater = Ridge(alpha=10).fit(
            design_scaler.transform(design_train),
            y_scaler.transform(shifted_latent[30][train_index, :dimensions]),
        )
        one_step = y_scaler.inverse_transform(
            updater.predict(
                design_scaler.transform(
                    np.c_[
                        contexts[0][test_index],
                        actions[0][test_index],
                        latent[test_index, :dimensions],
                    ]
                )
            )
        )
        output.append(
            {
                "race": race,
                "fold": fold,
                "model": f"decision_z{dimensions}",
                "dimensions": dimensions,
                "rollout_horizon_s": 30,
                "r2": float(
                    r2_score(
                        shifted_latent[30][test_index, :dimensions],
                        one_step,
                        multioutput="uniform_average",
                    )
                ),
                "mode": "recursive",
            }
        )

        eligible = test_index[frame.iloc[test_index].time_s.to_numpy(int) <= 360]
        prediction = latent[eligible, :dimensions].copy()
        for step, offset in enumerate((0, 30, 60, 90), start=1):
            prediction = y_scaler.inverse_transform(
                updater.predict(
                    design_scaler.transform(
                        np.c_[contexts[offset][eligible], actions[offset][eligible], prediction]
                    )
                )
            )
            if step in (2, 4):
                horizon = 30 * step
                output.append(
                    {
                        "race": race,
                        "fold": fold,
                        "model": f"decision_z{dimensions}",
                        "dimensions": dimensions,
                        "rollout_horizon_s": horizon,
                        "r2": float(
                            r2_score(
                                shifted_latent[horizon][eligible, :dimensions],
                                prediction,
                                multioutput="uniform_average",
                            )
                        ),
                        "mode": "recursive",
                    }
                )

        full_design_train = np.c_[contexts[0][train_index], actions[0][train_index], full[train_index]]
        full_scaler = StandardScaler().fit(full_design_train)
        full_model = Ridge(alpha=10).fit(
            full_scaler.transform(full_design_train),
            y_scaler.transform(shifted_latent[30][train_index, :dimensions]),
        )
        full_prediction = y_scaler.inverse_transform(
            full_model.predict(
                full_scaler.transform(
                    np.c_[contexts[0][test_index], actions[0][test_index], full[test_index]]
                )
            )
        )
        output.append(
            {
                "race": race,
                "fold": fold,
                "model": "full_history",
                "dimensions": dimensions,
                "rollout_horizon_s": 30,
                "r2": float(
                    r2_score(
                        shifted_latent[30][test_index, :dimensions],
                        full_prediction,
                        multioutput="uniform_average",
                    )
                ),
                "mode": "direct",
            }
        )
    return output


def analyze_fold(
    race: str,
    fold: int,
    frame: pd.DataFrame,
    train_index: np.ndarray,
    test_index: np.ndarray,
    X_joint: np.ndarray,
    joint_names: list[str],
    X_own: np.ndarray,
    transitions: dict[int, np.ndarray],
    outcomes: np.ndarray,
    utility_indices: list[int],
    joint_actions: dict[int, np.ndarray],
    own_action: np.ndarray,
    binary_actions: np.ndarray,
    own_commit120: np.ndarray,
    opp_commit120: np.ndarray,
    shifted: dict[int, tuple[pd.DataFrame, np.ndarray]],
    include_rate: bool,
) -> dict[str, pd.DataFrame]:
    train = frame.iloc[train_index].reset_index(drop=True)
    test = frame.iloc[test_index].reset_index(drop=True)
    context_encoder = ContextEncoder.fit(train)
    context_train = context_encoder.transform(train)
    context_test = context_encoder.transform(test)
    times_train = train.time_s.to_numpy(int)
    times_test = test.time_s.to_numpy(int)

    own_encoder = PredictiveCodeEncoder(maximum_dimensions=10).fit(
        X_own[train_index], times_train, context_train, own_commit120[train_index]
    )
    own_train = own_encoder.transform(X_own[train_index], times_train)
    own_test = own_encoder.transform(X_own[test_index], times_test)

    joint_encoder = PredictiveCodeEncoder(maximum_dimensions=20, base_components=128).fit(
        X_joint[train_index],
        times_train,
        context_train,
        np.c_[own_commit120[train_index], opp_commit120[train_index]],
    )
    joint_train = joint_encoder.transform(X_joint[train_index], times_train)
    joint_test = joint_encoder.transform(X_joint[test_index], times_test)

    future_signature = np.concatenate(
        [transitions[horizon] for horizon in (60, 120, 240)] + [outcomes], axis=1
    )
    utility = outcomes[:, utility_indices]
    decision_encoder = DecisionCodeEncoder(maximum_dimensions=64, base_components=128).fit(
        X_joint[train_index],
        times_train,
        context_train,
        future_signature[train_index],
        binary_actions[train_index],
        utility[train_index],
    )
    decision_train = decision_encoder.transform(X_joint[train_index], times_train)
    decision_test = decision_encoder.transform(X_joint[test_index], times_test)
    full_train = decision_encoder.scaled_history(X_joint[train_index], times_train)
    full_test = decision_encoder.scaled_history(X_joint[test_index], times_test)
    reference_train = decision_encoder.base_history(X_joint[train_index], times_train)
    reference_test = decision_encoder.base_history(X_joint[test_index], times_test)
    current_mask = np.array(["_lag0:" in name for name in joint_names])[decision_encoder.keep_]

    representations: dict[str, tuple[np.ndarray, np.ndarray, int]] = {
        "context": (np.empty((len(train), 0)), np.empty((len(test), 0)), 0),
        "current_joint_snapshot": (
            full_train[:, current_mask],
            full_test[:, current_mask],
            int(current_mask.sum()),
        ),
        "self_commitment_z8": (own_train[:, :8], own_test[:, :8], 8),
        "full_joint_history": (full_train, full_test, full_train.shape[1]),
        "full_history_pca128": (
            reference_train,
            reference_test,
            reference_train.shape[1],
        ),
    }
    for dimensions in (4, 8, 16):
        if dimensions <= joint_train.shape[1]:
            representations[f"joint_commitment_z{dimensions}"] = (
                joint_train[:, :dimensions],
                joint_test[:, :dimensions],
                dimensions,
            )
    for dimensions in (4, 8, 16, 32, 64):
        if dimensions <= decision_train.shape[1]:
            representations[f"decision_z{dimensions}"] = (
                decision_train[:, :dimensions],
                decision_test[:, :dimensions],
                dimensions,
            )
    history_pca = PCA(n_components=64, random_state=RACE_SEED[race] + fold).fit(full_train)
    history_train = history_pca.transform(full_train)
    history_test = history_pca.transform(full_test)
    representations["decision_z8_plus_history64"] = (
        np.c_[decision_train[:, :8], history_train],
        np.c_[decision_test[:, :8], history_test],
        72,
    )

    markov, outcome = representation_rows(
        race,
        fold,
        frame,
        train_index,
        test_index,
        context_train,
        context_test,
        representations,
        joint_actions,
        own_action,
        transitions,
        outcomes,
    )
    utility_scaler = StandardScaler().fit(utility[train_index])
    utility_train = utility_scaler.transform(utility[train_index])
    references = build_q_references(
        context_train,
        context_test,
        reference_train,
        reference_test,
        binary_actions[train_index],
        binary_actions[test_index],
        utility_train,
    )
    q_rows = []
    for model_name, (code_train, code_test, dimensions) in representations.items():
        q_rows.extend(
            q_fidelity_rows(
                race,
                fold,
                model_name,
                dimensions,
                context_train,
                context_test,
                code_train,
                code_test,
                binary_actions[train_index],
                utility_train,
                references,
            )
        )

    action_support = []
    for action_index, decision in enumerate(ACTION_DECISIONS):
        train_treatment = binary_actions[train_index, action_index].astype(int)
        test_treatment = binary_actions[test_index, action_index].astype(int)
        train_counts = np.bincount(train_treatment, minlength=2)
        test_counts = np.bincount(test_treatment, minlength=2)
        action_support.append(
            {
                "race": race,
                "fold": fold,
                "decision": decision,
                "train_prevalence": float(train_treatment.mean()),
                "test_prevalence": float(test_treatment.mean()),
                "train_min_class_n": int(train_counts.min()),
                "test_min_class_n": int(test_counts.min()),
                "estimable": bool(train_counts.min() >= 100 and test_counts.min() > 0),
            }
        )

    recursion = recursive_rows(
        race,
        fold,
        frame,
        train_index,
        test_index,
        context_encoder,
        decision_encoder,
        X_joint,
        shifted,
    )
    rate = []
    if include_rate:
        rate = rate_distortion_rows(
            race,
            fold,
            train,
            test,
            context_train,
            context_test,
            decision_train,
            decision_test,
            joint_actions[60][train_index],
            joint_actions[60][test_index],
            own_action[train_index],
            own_action[test_index],
            transitions[60][train_index],
            transitions[60][test_index],
            outcomes[train_index],
            outcomes[test_index],
            binary_actions[train_index],
            utility_train,
            references,
        )
    return {
        "markov": pd.DataFrame(markov),
        "outcome": pd.DataFrame(outcome),
        "q_fidelity": pd.DataFrame(q_rows),
        "action_support": pd.DataFrame(action_support),
        "recursion": pd.DataFrame(recursion),
        "rate": pd.DataFrame(rate),
    }


def analyze_race(
    race: str,
    fold_filter: int | None,
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    events: pd.DataFrame,
    rebuild: bool,
    include_rate: bool,
) -> None:
    print(f"preparing {race}", flush=True)
    frame = rows.query("year >= 2023 and race == @race").reset_index(drop=True)
    X_joint, joint_names = joint_history_matrix(frame, snapshots)
    X_own, _ = own_history_matrix(frame, snapshots, race)
    transitions = {
        horizon: transition_targets(frame, snapshots, horizon) for horizon in (60, 120, 240)
    }
    transition_values = {horizon: value[0] for horizon, value in transitions.items()}
    outcomes, _, utility_indices = decision_outcomes(frame, snapshots)
    own60, _ = event_action_matrix(frame, "own_action60")
    opp60, _ = event_action_matrix(frame, "opp_action60")
    own120, _ = event_action_matrix(frame, "own_commit120")
    opp120, _ = event_action_matrix(frame, "opp_commit120")
    own240, _ = event_action_matrix(frame, "own_action240")
    opp240, _ = event_action_matrix(frame, "opp_action240")
    joint_actions = {
        60: np.c_[own60, opp60],
        120: np.c_[own120, opp120],
        240: np.c_[own240, opp240],
    }
    binary_actions = binary_macro_actions(frame)
    shifted = {}
    for offset in (30, 60, 90, 120):
        shifted_frame = shifted_rows(frame, events, offset)
        shifted[offset] = (shifted_frame, joint_history_matrix(shifted_frame, snapshots)[0])
    del shifted_frame

    for fold, (train_index, test_index) in enumerate(
        GroupKFold(3).split(frame, groups=frame.game_id)
    ):
        if fold_filter is not None and fold != fold_filter:
            continue
        kinds = ["markov", "outcome", "q_fidelity", "action_support", "recursion"]
        if include_rate:
            kinds.append("rate")
        cached = {kind: None if rebuild else load_checkpoint(race, fold, kind) for kind in kinds}
        if all(value is not None for value in cached.values()):
            print(f"  fold {fold}: checkpoint", flush=True)
            continue
        print(f"  fold {fold}: fitting", flush=True)
        result = analyze_fold(
            race,
            fold,
            frame,
            train_index,
            test_index,
            X_joint,
            joint_names,
            X_own,
            transition_values,
            outcomes,
            utility_indices,
            joint_actions,
            own60,
            binary_actions,
            own120,
            opp120,
            shifted,
            include_rate,
        )
        for kind in kinds:
            save_checkpoint(result[kind], race, fold, kind)
        print(f"  fold {fold}: checkpointed", flush=True)


def collect(kind: str) -> pd.DataFrame:
    paths = sorted(CHECKPOINTS.glob(f"{CHECKPOINT_VERSION}_*_fold*_{kind}.csv"))
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True) if paths else pd.DataFrame()


def add_relative_metrics(markov: pd.DataFrame, outcome: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    markov = markov.copy()
    markov["retention_of_full_lift"] = np.nan
    markov["extra_history_bits_per_target"] = np.nan
    for (_, _, horizon), group in markov.groupby(["race", "fold", "horizon_s"]):
        context = group.loc[group.model.eq("context")].iloc[0]
        full = group.loc[group.model.eq("full_history_pca128")].iloc[0]
        denominator = max(1e-9, full.r2 - context.r2)
        index = group.index
        markov.loc[index, "retention_of_full_lift"] = (group.r2 - context.r2) / denominator
        markov.loc[index, "extra_history_bits_per_target"] = (
            group.gaussian_nll_bits - full.gaussian_nll_bits
        )
    outcome = outcome.copy()
    outcome["retention_of_full_lift"] = np.nan
    outcome["extra_history_bits_per_target"] = np.nan
    for (_, _), group in outcome.groupby(["race", "fold"]):
        context = group.loc[group.model.eq("context")].iloc[0]
        full = group.loc[group.model.eq("full_history_pca128")].iloc[0]
        denominator = max(1e-9, full.r2 - context.r2)
        index = group.index
        outcome.loc[index, "retention_of_full_lift"] = (group.r2 - context.r2) / denominator
        outcome.loc[index, "extra_history_bits_per_target"] = (
            group.gaussian_nll_bits - full.gaussian_nll_bits
        )
    return markov, outcome


def information_thresholds(
    rate: pd.DataFrame, markov: pd.DataFrame, outcome: pd.DataFrame
) -> pd.DataFrame:
    """Report the least observed finite rate meeting predeclared fidelity tolerances."""

    rows = []
    finite = rate.loc[np.isfinite(rate.rate_bits)].copy()
    summary = (
        finite.groupby(["race", "family", "model"], as_index=False)
        .agg(
            rate_bits=("rate_bits", "mean"),
            transition_r2=("transition_r2", "mean"),
            decision_r2=("decision_r2", "mean"),
            q_sign_agreement=("q_sign_agreement", "mean"),
            q_proxy_regret_sd=("q_proxy_regret_sd", "mean"),
        )
    )
    for race in RACES:
        race_rate = summary.loc[summary.race.eq(race)].copy()
        markov_race = markov.loc[markov.race.eq(race) & markov.horizon_s.eq(60)]
        outcome_race = outcome.loc[outcome.race.eq(race)]
        transition_context = markov_race.loc[markov_race.model.eq("context"), "r2"].mean()
        transition_reference = markov_race.loc[
            markov_race.model.eq("full_history_pca128"), "r2"
        ].mean()
        outcome_context = outcome_race.loc[outcome_race.model.eq("context"), "r2"].mean()
        outcome_reference = outcome_race.loc[
            outcome_race.model.eq("full_history_pca128"), "r2"
        ].mean()
        transition_threshold = transition_context + 0.95 * (
            transition_reference - transition_context
        )
        outcome_threshold = outcome_context + 0.90 * (outcome_reference - outcome_context)
        criteria = {
            "95pct_transition_lift": race_rate.transition_r2 >= transition_threshold,
            "90pct_action_outcome_lift": race_rate.decision_r2 >= outcome_threshold,
            "q_proxy_regret_le_0.05sd": (race_rate.q_proxy_regret_sd <= 0.05)
            & (race_rate.q_sign_agreement >= 0.90),
            "all_decision_tolerances": (race_rate.transition_r2 >= transition_threshold)
            & (race_rate.decision_r2 >= outcome_threshold)
            & (race_rate.q_proxy_regret_sd <= 0.05)
            & (race_rate.q_sign_agreement >= 0.90),
        }
        for criterion, accepted in criteria.items():
            candidates = race_rate.loc[accepted].sort_values("rate_bits")
            best = candidates.iloc[0] if len(candidates) else None
            rows.append(
                {
                    "race": race,
                    "criterion": criterion,
                    "satisfied": best is not None,
                    "minimum_observed_rate_bits": (
                        float(best.rate_bits) if best is not None else math.nan
                    ),
                    "model": str(best.model) if best is not None else "not_reached",
                    "family": str(best.family) if best is not None else "not_reached",
                    "transition_r2_threshold": transition_threshold,
                    "action_outcome_r2_threshold": outcome_threshold,
                    "q_regret_threshold_sd": 0.05,
                    "q_sign_agreement_threshold": 0.90,
                }
            )
    return pd.DataFrame(rows)


def make_figures(
    markov: pd.DataFrame,
    outcome: pd.DataFrame,
    q_fidelity: pd.DataFrame,
    recursion: pd.DataFrame,
    rate: pd.DataFrame,
) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")
    palette = {
        "self_commitment_z8": "#d95f02",
        "joint_commitment_z16": "#7570b3",
        "decision_z8": "#1b9e77",
        "decision_z16": "#66a61e",
        "decision_z32": "#006d2c",
        "decision_z64": "#00441b",
        "full_history_pca128": "#222222",
    }
    selected = list(palette)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), sharey=True)
    for axis, horizon in zip(axes, (60, 120, 240), strict=True):
        plot = markov.loc[markov.horizon_s.eq(horizon) & markov.model.isin(selected)]
        sns.barplot(
            data=plot,
            x="race",
            y="retention_of_full_lift",
            hue="model",
            palette=palette,
            errorbar="sd",
            ax=axis,
        )
        axis.axhline(0.95, color="#777777", linestyle="--", linewidth=1)
        axis.set_title(f"{horizon}-second transition")
        axis.set_xlabel("")
        axis.set_ylabel("retained full-history lift" if horizon == 60 else "")
        if horizon != 240:
            axis.get_legend().remove()
    axes[-1].legend(title="", bbox_to_anchor=(1.03, 1), loc="upper left", fontsize=9)
    fig.suptitle("Forecast compression is not automatically Markov sufficient", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "decision_markov_sufficiency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    outcome_selected = outcome.loc[outcome.model.isin(selected)]
    sns.barplot(
        data=outcome_selected,
        x="race",
        y="retention_of_full_lift",
        hue="model",
        palette=palette,
        errorbar="sd",
        ax=axes[0],
    )
    axes[0].set_title("Action-conditioned outcome prediction")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("retained full-history lift")
    axes[0].get_legend().remove()
    q_plot = q_fidelity.loc[q_fidelity.model.isin(selected)]
    sns.barplot(
        data=q_plot,
        x="race",
        y="q_proxy_regret_sd",
        hue="model",
        palette=palette,
        errorbar="sd",
        ax=axes[1],
    )
    axes[1].set_title("Observational action-ranking distortion")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("proxy regret (outcome SD)")
    axes[1].legend(title="", bbox_to_anchor=(1.03, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "decision_sufficiency.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    finite = rate.loc[np.isfinite(rate.rate_bits)].copy()
    family_palette = {
        "gaussian_continuous": "#1b9e77",
        "quantized_continuous": "#66a61e",
        "discrete_vq": "#7570b3",
        "discrete_hmm": "#e7298a",
        "hybrid_vq_residual": "#d95f02",
    }
    for axis, metric, title in zip(
        axes,
        ("transition_r2", "decision_r2", "q_proxy_regret_sd"),
        ("60-second transition", "Action-conditioned outcomes", "Action-ranking proxy regret"),
        strict=True,
    ):
        summary = (
            finite.groupby(["family", "model"], as_index=False)
            .agg(rate_bits=("rate_bits", "mean"), score=(metric, "mean"))
            .sort_values("rate_bits")
        )
        for family, group in summary.groupby("family"):
            axis.plot(
                group.rate_bits,
                group.score,
                marker="o",
                linewidth=1.8,
                label=family.replace("_", " "),
                color=family_palette[family],
            )
        axis.set_xscale("log", base=2)
        axis.set_xlabel("estimated bits / 30-second state")
        axis.set_ylabel(metric.replace("_", " "))
        axis.set_title(title)
    axes[-1].legend(title="", bbox_to_anchor=(1.03, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "decision_rate_distortion.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5.4))
    sns.lineplot(
        data=recursion.query("model != 'full_history'"),
        x="rollout_horizon_s",
        y="r2",
        hue="dimensions",
        style="race",
        markers=True,
        dashes=False,
        errorbar="sd",
        ax=axis,
    )
    axis.set_xlabel("recursive rollout horizon (seconds)")
    axis.set_ylabel("R² against re-encoded state")
    axis.set_title("Can the compact state update recursively?")
    axis.legend(bbox_to_anchor=(1.03, 1), loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "decision_recursive_update.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def finalize() -> None:
    markov, outcome = add_relative_metrics(collect("markov"), collect("outcome"))
    q_fidelity = collect("q_fidelity")
    action_support = collect("action_support")
    recursion = collect("recursion")
    rate = collect("rate")
    rate_interpretation = {
        "unquantized_continuous": "unbounded_precision",
        "gaussian_continuous": "gaussian_capacity_upper_bound",
        "quantized_continuous": "factorized_entropy_upper_bound",
        "discrete_vq": "empirical_symbol_entropy",
        "discrete_hmm": "empirical_symbol_entropy",
        "hybrid_vq_residual": "factorized_entropy_upper_bound",
    }
    rate["rate_interpretation"] = rate.family.map(rate_interpretation)
    rate["rate_is_upper_bound"] = rate.family.isin(
        ["gaussian_continuous", "quantized_continuous", "hybrid_vq_residual"]
    )
    thresholds = information_thresholds(rate, markov, outcome)
    save_table(markov, "decision_markov_sufficiency.csv")
    save_table(outcome, "decision_outcome_sufficiency.csv")
    save_table(q_fidelity, "decision_q_fidelity.csv")
    save_table(action_support, "decision_action_support.csv")
    save_table(recursion, "decision_recursive_update.csv")
    save_table(rate, "decision_rate_distortion.csv")
    save_table(thresholds, "decision_information_thresholds.csv")
    make_figures(markov, outcome, q_fidelity, recursion, rate)
    manifest = {
        "tables": sorted(path.name for path in TABLES.glob("*.csv")),
        "figures": sorted(path.name for path in FIGURES.glob("*.png")),
    }
    (ROOT / "outputs" / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "main", "finalize"), default="all")
    parser.add_argument("--race", choices=RACES)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--skip-rate", action="store_true")
    parser.add_argument("--rebuild-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.stage == "finalize":
        finalize()
        return
    print("loading joint trajectories", flush=True)
    snapshots = load_shards(ROOT, "snapshots").fillna(0)
    milestones = load_shards(ROOT, "milestones")
    human = snapshots.query("corpus == 'human_pro'").copy()
    events = categorize_commitments(milestones)
    rows = make_decision_rows(human, events)
    races = (args.race,) if args.race else RACES
    for race in races:
        analyze_race(
            race,
            args.fold,
            rows,
            human,
            events,
            args.rebuild_checkpoints,
            include_rate=not args.skip_rate,
        )
    if args.race is None and args.fold is None:
        finalize()


if __name__ == "__main__":
    main()
