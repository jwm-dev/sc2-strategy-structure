"""Compare causal discrete, continuous, soft, and switching-continuous history codes."""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from itertools import pairwise
from pathlib import Path

# Keep a long research sweep from saturating a remote workstation. Set
# SC2_ANALYSIS_THREADS explicitly to opt into a different limit.
_THREADS = os.environ.get("SC2_ANALYSIS_THREADS", "8")
for _variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_variable] = _THREADS

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import ruptures as rpt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, normalized_mutual_info_score, r2_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sc2_strategy.analysis import load_shards
from sc2_strategy.temporal import (
    COMMITMENT_TARGETS,
    attach_commitment_windows,
    categorize_commitments,
    causal_hmm_probabilities,
    fit_best_hmm,
    fit_history_pca,
    fit_temporal_scaler,
    hard_code,
    history_matrix,
    hybrid_residual,
    persistence_summary,
    restore_order,
    sequence_order,
    soft_code,
)

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
CHECKPOINTS = ROOT / "outputs" / "checkpoints" / "temporal"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)
RACES = ("Terran", "Protoss", "Zerg")
STATE_COUNTS = (2, 4, 8, 16, 24)
CONTINUOUS_DIMS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
HYBRIDS = tuple((states, dims) for states in (2, 4, 8) for dims in (1, 2, 4, 8, 16))
SELECTED_MODELS = {
    "context",
    "continuous_d8",
    "gmm_soft_k8",
    "hmm_hard_k8",
    "hmm_soft_k8",
    "hybrid_k4_d4",
    "raw_history",
}
SELECTED_PREDICTIVE_MODELS = {
    "predictive_continuous_d4",
    "predictive_continuous_d8",
    "predictive_gmm_soft_k8",
    "predictive_hmm_hard_k8",
    "predictive_hmm_soft_k8",
    "predictive_hybrid_k4_d4",
}
CHECKPOINT_VERSION = "v1"


def save_table(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(TABLES / name, index=False, float_format="%.6f")


def checkpoint_path(name: str) -> Path:
    return CHECKPOINTS / f"{CHECKPOINT_VERSION}_{name}.csv"


def save_checkpoint(frame: pd.DataFrame, name: str) -> None:
    """Atomically persist one completed work unit."""

    destination = checkpoint_path(name)
    partial = destination.with_suffix(".csv.partial")
    frame.to_csv(partial, index=False, float_format="%.9g")
    partial.replace(destination)


def load_checkpoint(name: str) -> pd.DataFrame | None:
    path = checkpoint_path(name)
    return pd.read_csv(path) if path.exists() else None


def context_matrix(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """A deliberately strong nonstrategic control for matchup and exact game time."""

    columns = ["opponent_race", "time_s"]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return encoder.fit_transform(train[columns]), encoder.transform(test[columns])


def _prediction_metrics(
    y_scaled: np.ndarray,
    prediction: np.ndarray,
    y_counts: np.ndarray,
    target_names: list[str],
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    if mask is None:
        mask = np.ones(len(y_scaled), dtype=bool)
    if mask.sum() < 10:
        return {"r2": math.nan, "macro_ap": math.nan, "ap_skill": math.nan}
    truth = y_scaled[mask]
    predicted = prediction[mask]
    r2 = r2_score(truth, predicted, multioutput="uniform_average")
    aps = []
    skills = []
    for index, _ in enumerate(target_names):
        binary = y_counts[mask, index] > 0
        prevalence = binary.mean()
        if prevalence <= 0 or prevalence >= 1:
            continue
        ap = average_precision_score(binary, predicted[:, index])
        aps.append(ap)
        skills.append((ap - prevalence) / max(1e-9, 1 - prevalence))
    return {
        "r2": float(r2),
        "macro_ap": float(np.mean(aps)) if aps else math.nan,
        "ap_skill": float(np.mean(skills)) if skills else math.nan,
    }


def decode_commitments(
    train: pd.DataFrame,
    test: pd.DataFrame,
    train_code: np.ndarray,
    test_code: np.ndarray,
    y_train_counts: np.ndarray,
    y_test_counts: np.ndarray,
) -> tuple[dict[str, float], dict[str, object]]:
    context_train, context_test = context_matrix(train, test)
    design_train = np.c_[context_train, train_code]
    design_test = np.c_[context_test, test_code]
    y_train = np.log1p(y_train_counts)
    y_test = np.log1p(y_test_counts)
    keep = np.nanstd(y_train, axis=0) > 1e-8
    target_names = list(np.asarray(COMMITMENT_TARGETS)[keep])
    y_scaler = StandardScaler().fit(y_train[:, keep])
    scaled_train = y_scaler.transform(y_train[:, keep])
    scaled_test = y_scaler.transform(y_test[:, keep])
    model = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(design_train, scaled_train)
    prediction = model.predict(design_test)
    metrics = _prediction_metrics(scaled_test, prediction, y_test_counts[:, keep], target_names)
    detail = {
        "scaled_test": scaled_test,
        "prediction": prediction,
        "counts_test": y_test_counts[:, keep],
        "target_names": target_names,
    }
    return metrics, detail


def target_metrics(detail: dict[str, object]) -> list[dict[str, float | str]]:
    truth = detail["scaled_test"]
    prediction = detail["prediction"]
    counts = detail["counts_test"]
    names = detail["target_names"]
    output = []
    for index, name in enumerate(names):
        binary = counts[:, index] > 0
        prevalence = binary.mean()
        ap = (
            average_precision_score(binary, prediction[:, index])
            if 0 < prevalence < 1
            else math.nan
        )
        output.append(
            {
                "target": name,
                "r2": r2_score(truth[:, index], prediction[:, index]),
                "average_precision": ap,
                "prevalence": prevalence,
            }
        )
    return output


def build_codes(
    frame: pd.DataFrame,
    X: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    scaling: str,
    state_counts: tuple[int, ...] = STATE_COUNTS,
    continuous_dims: tuple[int, ...] = CONTINUOUS_DIMS,
    hybrids: tuple[tuple[int, int], ...] = HYBRIDS,
    include_gmm: bool = True,
    seed: int = 31,
) -> tuple[list[tuple[dict[str, object], np.ndarray, np.ndarray]], list[dict[str, float]]]:
    train = frame.iloc[train_index].reset_index(drop=True)
    test = frame.iloc[test_index].reset_index(drop=True)
    scaler = fit_temporal_scaler(X[train_index], train.time_s.to_numpy(int), scaling)
    X_train = scaler.transform(X[train_index], train.time_s.to_numpy(int))
    X_test = scaler.transform(X[test_index], test.time_s.to_numpy(int))
    keep = np.nanstd(X_train, axis=0) > 1e-8
    X_train, X_test = X_train[:, keep], X_test[:, keep]
    maximum_components = max(16, max(continuous_dims, default=0))
    pca = fit_history_pca(X_train, maximum_components=maximum_components)
    Z_train, Z_test = pca.transform(X_train), pca.transform(X_test)
    base_dimensions = min(16, Z_train.shape[1])
    base_scaler = StandardScaler().fit(Z_train[:, :base_dimensions])
    B_train = base_scaler.transform(Z_train[:, :base_dimensions])
    B_test = base_scaler.transform(Z_test[:, :base_dimensions])

    representations: list[tuple[dict[str, object], np.ndarray, np.ndarray]] = []
    diagnostics: list[dict[str, float]] = []
    representations.append(
        (
            {
                "model": "raw_history",
                "family": "raw_history",
                "states": 0,
                "continuous_dims": X.shape[1],
                "code_channels": X.shape[1],
                "capacity_bits": math.nan,
            },
            X_train,
            X_test,
        )
    )
    for dims in continuous_dims:
        if dims <= Z_train.shape[1]:
            representations.append(
                (
                    {
                        "model": f"continuous_d{dims}",
                        "family": "continuous",
                        "states": 0,
                        "continuous_dims": dims,
                        "code_channels": dims,
                        "capacity_bits": math.nan,
                    },
                    Z_train[:, :dims],
                    Z_test[:, :dims],
                )
            )

    train_order, train_lengths = sequence_order(train)
    test_order, test_lengths = sequence_order(test)
    hmm_cache = {}
    for states in state_counts:
        if states >= len(B_train) // 20:
            continue
        if include_gmm:
            mixture = GaussianMixture(
                n_components=states,
                covariance_type="diag",
                reg_covar=1e-3,
                n_init=2 if states <= 8 else 1,
                max_iter=200,
                random_state=seed + states,
            ).fit(B_train)
            train_probability = mixture.predict_proba(B_train)
            test_probability = mixture.predict_proba(B_test)
            representations.append(
                (
                    {
                        "model": f"gmm_soft_k{states}",
                        "family": "gmm_soft",
                        "states": states,
                        "continuous_dims": 0,
                        "code_channels": states - 1,
                        "capacity_bits": math.log2(states),
                    },
                    soft_code(train_probability),
                    soft_code(test_probability),
                )
            )

        hmm = fit_best_hmm(
            B_train[train_order],
            train_lengths,
            states=states,
            seed=seed + states,
            restarts=2 if states <= 8 else 1,
        )
        train_probability = restore_order(
            causal_hmm_probabilities(hmm, B_train[train_order], train_lengths), train_order
        )
        test_probability = restore_order(
            causal_hmm_probabilities(hmm, B_test[test_order], test_lengths), test_order
        )
        hmm_cache[states] = (hmm, train_probability, test_probability)
        for family, train_code, test_code in (
            ("hmm_hard", hard_code(train_probability), hard_code(test_probability)),
            ("hmm_soft", soft_code(train_probability), soft_code(test_probability)),
        ):
            representations.append(
                (
                    {
                        "model": f"{family}_k{states}",
                        "family": family,
                        "states": states,
                        "continuous_dims": 0,
                        "code_channels": states - 1,
                        "capacity_bits": math.log2(states),
                    },
                    train_code,
                    test_code,
                )
            )
        persistence = persistence_summary(test, test_probability)
        diagnostics.append(
            {
                "states": states,
                "time_nmi": normalized_mutual_info_score(
                    test.time_s, test_probability.argmax(axis=1)
                ),
                "matchup_nmi": normalized_mutual_info_score(
                    test.opponent_race, test_probability.argmax(axis=1)
                ),
                "test_log_likelihood_per_row": hmm.score(B_test[test_order], test_lengths)
                / len(test),
            }
            | persistence
        )

    for states, dims in hybrids:
        if states not in hmm_cache:
            continue
        hmm, train_probability, test_probability = hmm_cache[states]
        residual_train = hybrid_residual(B_train, train_probability, hmm)
        residual_test = hybrid_residual(B_test, test_probability, hmm)
        residual_dimensions = min(
            max(d for k, d in hybrids if k == states), residual_train.shape[1]
        )
        residual_pca = PCA(n_components=residual_dimensions, random_state=seed).fit(residual_train)
        continuous_train = residual_pca.transform(residual_train)
        continuous_test = residual_pca.transform(residual_test)
        if dims > continuous_train.shape[1]:
            continue
        representations.append(
            (
                {
                    "model": f"hybrid_k{states}_d{dims}",
                    "family": "hybrid",
                    "states": states,
                    "continuous_dims": dims,
                    "code_channels": states - 1 + dims,
                    "capacity_bits": math.log2(states),
                },
                np.c_[soft_code(train_probability), continuous_train[:, :dims]],
                np.c_[soft_code(test_probability), continuous_test[:, :dims]],
            )
        )
    return representations, diagnostics


def build_predictive_codes(
    frame: pd.DataFrame,
    X: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    y_train_counts: np.ndarray,
    state_counts: tuple[int, ...] = STATE_COUNTS,
    seed: int = 73,
) -> tuple[list[tuple[dict[str, object], np.ndarray, np.ndarray]], list[dict[str, float]]]:
    """Learn target-aware continuous directions, then test discrete/switching structure within them."""

    train = frame.iloc[train_index].reset_index(drop=True)
    test = frame.iloc[test_index].reset_index(drop=True)
    scaler = fit_temporal_scaler(X[train_index], train.time_s.to_numpy(int), "time_standard")
    X_train = scaler.transform(X[train_index], train.time_s.to_numpy(int))
    X_test = scaler.transform(X[test_index], test.time_s.to_numpy(int))
    keep_x = np.nanstd(X_train, axis=0) > 1e-8
    X_train, X_test = X_train[:, keep_x], X_test[:, keep_x]

    y_train = np.log1p(y_train_counts)
    keep_y = np.nanstd(y_train, axis=0) > 1e-8
    y_train = StandardScaler().fit_transform(y_train[:, keep_y])
    context_train, context_test = context_matrix(train, test)
    design_scaler = StandardScaler().fit(np.c_[context_train, X_train])
    design_train = design_scaler.transform(np.c_[context_train, X_train])
    design_test = design_scaler.transform(np.c_[context_test, X_test])
    full_predictor = Ridge(alpha=10).fit(design_train, y_train)
    context_dimensions = context_train.shape[1]
    history_coefficients = full_predictor.coef_[:, context_dimensions:]
    history_prediction_train = design_train[:, context_dimensions:] @ history_coefficients.T
    history_prediction_test = design_test[:, context_dimensions:] @ history_coefficients.T
    maximum_dimensions = min(
        10, history_prediction_train.shape[1], np.linalg.matrix_rank(history_prediction_train)
    )
    predictive_pca = PCA(n_components=maximum_dimensions, random_state=seed).fit(
        history_prediction_train
    )
    P_train = predictive_pca.transform(history_prediction_train)
    P_test = predictive_pca.transform(history_prediction_test)

    representations = []
    diagnostics = []
    for dimensions in (1, 2, 4, 8, 10):
        if dimensions <= maximum_dimensions:
            representations.append(
                (
                    {
                        "model": f"predictive_continuous_d{dimensions}",
                        "family": "predictive_continuous",
                        "states": 0,
                        "continuous_dims": dimensions,
                        "code_channels": dimensions,
                        "capacity_bits": math.nan,
                    },
                    P_train[:, :dimensions],
                    P_test[:, :dimensions],
                )
            )

    base_scaler = StandardScaler().fit(P_train)
    B_train, B_test = base_scaler.transform(P_train), base_scaler.transform(P_test)
    train_order, train_lengths = sequence_order(train)
    test_order, test_lengths = sequence_order(test)
    hmm_cache = {}
    for states in state_counts:
        mixture = GaussianMixture(
            n_components=states,
            covariance_type="diag",
            reg_covar=1e-3,
            n_init=2 if states <= 8 else 1,
            max_iter=200,
            random_state=seed + states,
        ).fit(B_train)
        mixture_train = mixture.predict_proba(B_train)
        mixture_test = mixture.predict_proba(B_test)
        representations.append(
            (
                {
                    "model": f"predictive_gmm_soft_k{states}",
                    "family": "predictive_gmm_soft",
                    "states": states,
                    "continuous_dims": 0,
                    "code_channels": states - 1,
                    "capacity_bits": math.log2(states),
                },
                soft_code(mixture_train),
                soft_code(mixture_test),
            )
        )
        hmm = fit_best_hmm(
            B_train[train_order],
            train_lengths,
            states=states,
            seed=seed + states,
            restarts=2 if states <= 8 else 1,
        )
        train_probability = restore_order(
            causal_hmm_probabilities(hmm, B_train[train_order], train_lengths), train_order
        )
        test_probability = restore_order(
            causal_hmm_probabilities(hmm, B_test[test_order], test_lengths), test_order
        )
        hmm_cache[states] = (hmm, train_probability, test_probability)
        for family, train_code, test_code in (
            (
                "predictive_hmm_hard",
                hard_code(train_probability),
                hard_code(test_probability),
            ),
            (
                "predictive_hmm_soft",
                soft_code(train_probability),
                soft_code(test_probability),
            ),
        ):
            representations.append(
                (
                    {
                        "model": f"{family}_k{states}",
                        "family": family,
                        "states": states,
                        "continuous_dims": 0,
                        "code_channels": states - 1,
                        "capacity_bits": math.log2(states),
                    },
                    train_code,
                    test_code,
                )
            )
        diagnostics.append(
            {
                "states": states,
                "time_nmi": normalized_mutual_info_score(
                    test.time_s, test_probability.argmax(axis=1)
                ),
                "matchup_nmi": normalized_mutual_info_score(
                    test.opponent_race, test_probability.argmax(axis=1)
                ),
            }
            | persistence_summary(test, test_probability)
        )

    for states in (2, 4, 8):
        if states not in hmm_cache:
            continue
        hmm, train_probability, test_probability = hmm_cache[states]
        residual_train = hybrid_residual(B_train, train_probability, hmm)
        residual_test = hybrid_residual(B_test, test_probability, hmm)
        maximum_residual = min(8, residual_train.shape[1])
        residual_pca = PCA(n_components=maximum_residual, random_state=seed).fit(residual_train)
        continuous_train = residual_pca.transform(residual_train)
        continuous_test = residual_pca.transform(residual_test)
        for dimensions in (1, 2, 4, 8):
            if dimensions > maximum_residual:
                continue
            representations.append(
                (
                    {
                        "model": f"predictive_hybrid_k{states}_d{dimensions}",
                        "family": "predictive_hybrid",
                        "states": states,
                        "continuous_dims": dimensions,
                        "code_channels": states - 1 + dimensions,
                        "capacity_bits": math.log2(states),
                    },
                    np.c_[soft_code(train_probability), continuous_train[:, :dimensions]],
                    np.c_[soft_code(test_probability), continuous_test[:, :dimensions]],
                )
            )
    return representations, diagnostics


def evaluate_split(
    frame: pd.DataFrame,
    X: np.ndarray,
    train_index: np.ndarray,
    test_index: np.ndarray,
    race: str,
    split_label: str,
    scaling: str,
    state_counts: tuple[int, ...] = STATE_COUNTS,
    continuous_dims: tuple[int, ...] = CONTINUOUS_DIMS,
    hybrids: tuple[tuple[int, int], ...] = HYBRIDS,
    include_gmm: bool = True,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    train = frame.iloc[train_index].reset_index(drop=True)
    test = frame.iloc[test_index].reset_index(drop=True)
    y_columns = [f"future_{target}" for target in COMMITMENT_TARGETS]
    y_train = train[y_columns].to_numpy(float)
    y_test = test[y_columns].to_numpy(float)
    representations, diagnostics = build_codes(
        frame,
        X,
        train_index,
        test_index,
        scaling,
        state_counts=state_counts,
        continuous_dims=continuous_dims,
        hybrids=hybrids,
        include_gmm=include_gmm,
        seed=31 + abs(hash((race, split_label, scaling))) % 10000,
    )
    representations.insert(
        0,
        (
            {
                "model": "context",
                "family": "context",
                "states": 0,
                "continuous_dims": 0,
                "code_channels": 0,
                "capacity_bits": 0.0,
            },
            np.empty((len(train), 0)),
            np.empty((len(test), 0)),
        ),
    )
    scores = []
    matchup_scores = []
    per_target = []
    for metadata, train_code, test_code in representations:
        metrics, detail = decode_commitments(train, test, train_code, test_code, y_train, y_test)
        base = {
            "race": race,
            "split": split_label,
            "scaling": scaling,
            "n_train": len(train),
            "n_test": len(test),
        } | metadata
        scores.append(base | metrics)
        if metadata["model"] in SELECTED_MODELS:
            for target_row in target_metrics(detail):
                per_target.append(base | target_row)
            for opponent_race in RACES:
                mask = test.opponent_race.eq(opponent_race).to_numpy()
                subgroup = _prediction_metrics(
                    detail["scaled_test"],
                    detail["prediction"],
                    detail["counts_test"],
                    detail["target_names"],
                    mask,
                )
                matchup_scores.append(base | {"opponent_race": opponent_race} | subgroup)
    diagnostic_rows = [
        {"race": race, "split": split_label, "scaling": scaling} | row for row in diagnostics
    ]
    return scores, matchup_scores, per_target, diagnostic_rows


def aggregate_frontier(results: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "race",
        "model",
        "family",
        "states",
        "continuous_dims",
        "code_channels",
        "capacity_bits",
    ]
    summary = (
        results.groupby(keys, dropna=False)
        .agg(
            mean_r2=("r2", "mean"),
            std_r2=("r2", "std"),
            mean_macro_ap=("macro_ap", "mean"),
            mean_ap_skill=("ap_skill", "mean"),
            folds=("split", "nunique"),
        )
        .reset_index()
    )
    summary["retention_of_best_lift"] = np.nan
    for race in RACES:
        mask = summary.race.eq(race)
        context = summary.loc[mask & summary.model.eq("context"), "mean_r2"].iloc[0]
        best = summary.loc[mask, "mean_r2"].max()
        denominator = max(1e-9, best - context)
        summary.loc[mask, "retention_of_best_lift"] = (
            summary.loc[mask, "mean_r2"] - context
        ) / denominator
    return summary


def main_sweep(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    races: tuple[str, ...] = RACES,
    only_fold: int | None = None,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores, matchups, targets, diagnostics = [], [], [], []
    recent = rows.query("year >= 2023").copy()
    for race in races:
        print(f"  main sweep: {race}", flush=True)
        frame = recent.query("race == @race").reset_index(drop=True)
        X, _ = history_matrix(frame, snapshots, race, history_span=120)
        for fold, (train_index, test_index) in enumerate(
            GroupKFold(3).split(frame, groups=frame.game_id)
        ):
            if only_fold is not None and fold != only_fold:
                continue
            names = [
                f"main_{race.lower()}_fold{fold}_{kind}"
                for kind in ("scores", "matchups", "targets", "diagnostics")
            ]
            cached = [None if rebuild else load_checkpoint(name) for name in names]
            if all(frame_part is not None for frame_part in cached):
                print(f"    fold {fold}: checkpoint", flush=True)
                output = cached
            else:
                print(f"    fold {fold}: fitting", flush=True)
                output = evaluate_split(
                    frame,
                    X,
                    train_index,
                    test_index,
                    race,
                    split_label=f"fold{fold}",
                    scaling="time_standard",
                )
                for name, frame_part in zip(names, output, strict=True):
                    save_checkpoint(pd.DataFrame(frame_part), name)
            for destination, source in zip(
                (scores, matchups, targets, diagnostics), output, strict=True
            ):
                destination.extend(pd.DataFrame(source).to_dict("records"))
    return tuple(map(pd.DataFrame, (scores, matchups, targets, diagnostics)))


def continuous_extension_analysis(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    races: tuple[str, ...] = RACES,
    only_fold: int | None = None,
    rebuild: bool = False,
) -> pd.DataFrame:
    """Extend the continuous frontier after the expensive temporal fits are checkpointed."""

    output = []
    recent = rows.query("year >= 2023").copy()
    dimensions = (32, 48, 64, 96, 128)
    for race in races:
        frame = recent.query("race == @race").reset_index(drop=True)
        X, _ = history_matrix(frame, snapshots, race, history_span=120)
        for fold, (train_index, test_index) in enumerate(
            GroupKFold(3).split(frame, groups=frame.game_id)
        ):
            if only_fold is not None and fold != only_fold:
                continue
            name = f"continuous_extension_{race.lower()}_fold{fold}"
            cached = None if rebuild else load_checkpoint(name)
            if cached is not None:
                output.extend(cached.to_dict("records"))
                continue
            print(f"  continuous extension: {race} fold {fold}", flush=True)
            scores, _, _, _ = evaluate_split(
                frame,
                X,
                train_index,
                test_index,
                race,
                split_label=f"fold{fold}",
                scaling="time_standard",
                state_counts=(),
                continuous_dims=dimensions,
                hybrids=(),
                include_gmm=False,
            )
            selected = [row for row in scores if row["model"] != "context"]
            save_checkpoint(pd.DataFrame(selected), name)
            output.extend(selected)
    return pd.DataFrame(output)


def predictive_bottleneck_analysis(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    races: tuple[str, ...] = RACES,
    only_fold: int | None = None,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scores, matchups, targets, diagnostics = [], [], [], []
    recent = rows.query("year >= 2023").copy()
    y_columns = [f"future_{target}" for target in COMMITMENT_TARGETS]
    for race in races:
        frame = recent.query("race == @race").reset_index(drop=True)
        X, _ = history_matrix(frame, snapshots, race, history_span=120)
        for fold, (train_index, test_index) in enumerate(
            GroupKFold(3).split(frame, groups=frame.game_id)
        ):
            if only_fold is not None and fold != only_fold:
                continue
            names = [
                f"predictive_rrr_{race.lower()}_fold{fold}_{kind}"
                for kind in ("scores", "matchups", "targets", "diagnostics")
            ]
            cached = [None if rebuild else load_checkpoint(name) for name in names]
            if all(frame_part is not None for frame_part in cached):
                output = cached
            else:
                print(f"  predictive bottleneck: {race} fold {fold}", flush=True)
                train = frame.iloc[train_index].reset_index(drop=True)
                test = frame.iloc[test_index].reset_index(drop=True)
                y_train = train[y_columns].to_numpy(float)
                y_test = test[y_columns].to_numpy(float)
                representations, diagnostic_rows = build_predictive_codes(
                    frame,
                    X,
                    train_index,
                    test_index,
                    y_train,
                    seed=73 + fold,
                )
                score_rows, matchup_rows, target_rows = [], [], []
                for metadata, train_code, test_code in representations:
                    metrics, detail = decode_commitments(
                        train, test, train_code, test_code, y_train, y_test
                    )
                    base = {
                        "race": race,
                        "split": f"fold{fold}",
                        "scaling": "time_standard",
                        "n_train": len(train),
                        "n_test": len(test),
                    } | metadata
                    score_rows.append(base | metrics)
                    if metadata["model"] in SELECTED_PREDICTIVE_MODELS:
                        for row in target_metrics(detail):
                            target_rows.append(base | row)
                        for opponent_race in RACES:
                            mask = test.opponent_race.eq(opponent_race).to_numpy()
                            subgroup = _prediction_metrics(
                                detail["scaled_test"],
                                detail["prediction"],
                                detail["counts_test"],
                                detail["target_names"],
                                mask,
                            )
                            matchup_rows.append(base | {"opponent_race": opponent_race} | subgroup)
                diagnostics_with_context = [
                    {
                        "race": race,
                        "split": f"fold{fold}",
                        "scaling": "time_standard",
                    }
                    | row
                    for row in diagnostic_rows
                ]
                output = (score_rows, matchup_rows, target_rows, diagnostics_with_context)
                for name, frame_part in zip(names, output, strict=True):
                    save_checkpoint(pd.DataFrame(frame_part), name)
            for destination, source in zip(
                (scores, matchups, targets, diagnostics), output, strict=True
            ):
                destination.extend(pd.DataFrame(source).to_dict("records"))
    return tuple(map(pd.DataFrame, (scores, matchups, targets, diagnostics)))


def cross_era_analysis(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    races: tuple[str, ...] = RACES,
    rebuild: bool = False,
) -> pd.DataFrame:
    output = []
    wanted = {
        "context",
        "continuous_d8",
        "hmm_hard_k8",
        "hmm_soft_k8",
        "hybrid_k4_d4",
        "raw_history",
    }
    for race in races:
        print(f"  era transfer: {race}", flush=True)
        name = f"cross_era_{race.lower()}"
        cached = None if rebuild else load_checkpoint(name)
        if cached is not None:
            output.extend(cached.to_dict("records"))
            continue
        race_output = []
        frame = rows.query("race == @race").reset_index(drop=True)
        X, _ = history_matrix(frame, snapshots, race, history_span=120)
        period = np.where(frame.year.eq(2019), "2019", "recent")
        for train_period, test_period in (("2019", "recent"), ("recent", "2019")):
            train_index = np.flatnonzero(period == train_period)
            test_index = np.flatnonzero(period == test_period)
            scores, _, _, _ = evaluate_split(
                frame,
                X,
                train_index,
                test_index,
                race,
                split_label=f"{train_period}_to_{test_period}",
                scaling="time_standard",
                state_counts=(4, 8),
                continuous_dims=(8,),
                hybrids=((4, 4),),
                include_gmm=False,
            )
            race_output.extend(row for row in scores if row["model"] in wanted)
        save_checkpoint(pd.DataFrame(race_output), name)
        output.extend(race_output)
    return pd.DataFrame(output)


def predictive_cross_era_analysis(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    races: tuple[str, ...] = RACES,
    rebuild: bool = False,
) -> pd.DataFrame:
    output = []
    wanted = {
        "predictive_continuous_d4",
        "predictive_continuous_d8",
        "predictive_continuous_d10",
        "predictive_hmm_hard_k8",
        "predictive_hmm_soft_k8",
        "predictive_hmm_hard_k24",
        "predictive_hmm_soft_k24",
        "predictive_gmm_soft_k24",
        "predictive_hybrid_k4_d4",
        "predictive_hybrid_k8_d8",
    }
    y_columns = [f"future_{target}" for target in COMMITMENT_TARGETS]
    for race in races:
        name = f"predictive_cross_era_{race.lower()}"
        cached = None if rebuild else load_checkpoint(name)
        if cached is not None:
            output.extend(cached.to_dict("records"))
            continue
        print(f"  predictive era transfer: {race}", flush=True)
        race_output = []
        frame = rows.query("race == @race").reset_index(drop=True)
        X, _ = history_matrix(frame, snapshots, race, history_span=120)
        period = np.where(frame.year.eq(2019), "2019", "recent")
        for train_period, test_period in (("2019", "recent"), ("recent", "2019")):
            train_index = np.flatnonzero(period == train_period)
            test_index = np.flatnonzero(period == test_period)
            train = frame.iloc[train_index].reset_index(drop=True)
            test = frame.iloc[test_index].reset_index(drop=True)
            y_train = train[y_columns].to_numpy(float)
            y_test = test[y_columns].to_numpy(float)
            representations, _ = build_predictive_codes(
                frame,
                X,
                train_index,
                test_index,
                y_train,
                state_counts=(4, 8, 24),
                seed=97,
            )
            for metadata, train_code, test_code in representations:
                if metadata["model"] not in wanted:
                    continue
                metrics, _ = decode_commitments(train, test, train_code, test_code, y_train, y_test)
                race_output.append(
                    {
                        "race": race,
                        "split": f"{train_period}_to_{test_period}",
                        "scaling": "time_standard",
                        "n_train": len(train),
                        "n_test": len(test),
                    }
                    | metadata
                    | metrics
                )
        save_checkpoint(pd.DataFrame(race_output), name)
        output.extend(race_output)
    return pd.DataFrame(output)


def sensitivity_analysis(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    races: tuple[str, ...] = RACES,
    rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    artifact_output = []
    history_output = []
    recent = rows.query("year >= 2023").copy()
    wanted = {
        "context",
        "continuous_d8",
        "hmm_hard_k8",
        "hmm_soft_k8",
        "hybrid_k4_d4",
        "raw_history",
    }
    for race in races:
        artifact_name = f"artifact_{race.lower()}"
        history_name = f"history_span_{race.lower()}"
        cached_artifact = None if rebuild else load_checkpoint(artifact_name)
        cached_history = None if rebuild else load_checkpoint(history_name)
        if cached_artifact is not None and cached_history is not None:
            artifact_output.extend(cached_artifact.to_dict("records"))
            history_output.extend(cached_history.to_dict("records"))
            continue
        race_artifact = []
        race_history = []
        frame = recent.query("race == @race").reset_index(drop=True)
        train_index, test_index = next(GroupKFold(3).split(frame, groups=frame.game_id))
        X, _ = history_matrix(frame, snapshots, race, history_span=120)
        for scaling in ("global_standard", "time_standard", "time_robust"):
            print(f"  scaling: {race} {scaling}", flush=True)
            scores, _, _, diagnostics = evaluate_split(
                frame,
                X,
                train_index,
                test_index,
                race,
                split_label="fixed_holdout",
                scaling=scaling,
                state_counts=(4, 8),
                continuous_dims=(8,),
                hybrids=((4, 4),),
                include_gmm=False,
            )
            race_artifact.extend(row for row in scores if row["model"] in wanted)
            for row in diagnostics:
                row["record_type"] = "hmm_diagnostic"
                race_artifact.append(row)
        for span in (0, 60, 120):
            print(f"  history span: {race} {span}s", flush=True)
            X_span, _ = history_matrix(frame, snapshots, race, history_span=span)
            scores, _, _, _ = evaluate_split(
                frame,
                X_span,
                train_index,
                test_index,
                race,
                split_label="fixed_holdout",
                scaling="time_standard",
                state_counts=(4, 8),
                continuous_dims=(8,),
                hybrids=((4, 4),),
                include_gmm=False,
            )
            for row in scores:
                if row["model"] in wanted:
                    row["history_span_s"] = span
                    race_history.append(row)
        save_checkpoint(pd.DataFrame(race_artifact), artifact_name)
        save_checkpoint(pd.DataFrame(race_history), history_name)
        artifact_output.extend(race_artifact)
        history_output.extend(race_history)
    return pd.DataFrame(artifact_output), pd.DataFrame(history_output)


def change_point_analysis(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    events: pd.DataFrame,
    races: tuple[str, ...] = RACES,
    rebuild: bool = False,
) -> pd.DataFrame:
    near = attach_commitment_windows(
        snapshots.query("corpus == 'human_pro' and year >= 2023"),
        events.query("corpus == 'human_pro'"),
        past_horizon=30,
        future_horizon=60,
    )
    # Restrict alignment to relatively sparse directional commitments. Including routine army,
    # upgrades, defense, or every production structure makes almost every 90-second window positive
    # and turns the test into a prevalence artifact.
    major = ["expansion", "air_production", "tech"]
    near["near_major"] = (
        near[[f"past_{target}" for target in major] + [f"future_{target}" for target in major]]
        .sum(axis=1)
        .gt(0)
    )
    near_lookup = near.set_index(["game_id", "player_id", "time_s"])["near_major"]
    output = []
    recent = rows.query("year >= 2023").copy()
    for race in races:
        name = f"change_points_{race.lower()}"
        cached = None if rebuild else load_checkpoint(name)
        if cached is not None:
            output.extend(cached.to_dict("records"))
            continue
        race_output = []
        frame = recent.query("race == @race").reset_index(drop=True)
        X, _ = history_matrix(frame, snapshots, race, history_span=120)
        for scaling in ("time_standard", "time_robust"):
            scaler = fit_temporal_scaler(X, frame.time_s.to_numpy(int), scaling)
            transformed = scaler.transform(X, frame.time_s.to_numpy(int))
            keep = transformed.std(axis=0) > 1e-8
            Z = PCA(n_components=min(8, keep.sum()), random_state=41).fit_transform(
                transformed[:, keep]
            )
            Z = StandardScaler().fit_transform(Z)
            working = frame[["game_id", "player_id", "time_s"]].copy()
            working["near_major"] = [
                bool(near_lookup.get((row.game_id, row.player_id, row.time_s), False))
                for row in working.itertuples()
            ]
            expected_by_time = working.groupby("time_s").near_major.mean()
            for penalty in (2, 4, 8, 16):
                change_locations = []
                segment_lengths = []
                trajectories = 0
                for _, group in working.groupby(["game_id", "player_id"]):
                    group = group.sort_values("time_s")
                    if len(group) < 6:
                        continue
                    trajectories += 1
                    indices = group.index.to_numpy(int)
                    breakpoints = (
                        rpt.Pelt(model="l2", min_size=2, jump=1)
                        .fit(Z[indices])
                        .predict(pen=penalty)
                    )
                    endpoints = [0] + breakpoints
                    segment_lengths.extend(
                        (right - left) * 30 for left, right in pairwise(endpoints)
                    )
                    change_locations.extend(indices[position] for position in breakpoints[:-1])
                if change_locations:
                    observed = working.loc[change_locations, "near_major"].mean()
                    expected = np.mean(
                        [
                            expected_by_time.loc[working.loc[index, "time_s"]]
                            for index in change_locations
                        ]
                    )
                else:
                    observed, expected = math.nan, math.nan
                race_output.append(
                    {
                        "race": race,
                        "scaling": scaling,
                        "penalty": penalty,
                        "trajectories": trajectories,
                        "change_points": len(change_locations),
                        "change_points_per_trajectory": len(change_locations)
                        / max(1, trajectories),
                        "median_segment_s": np.median(segment_lengths)
                        if segment_lengths
                        else math.nan,
                        "commitment_alignment": observed,
                        "time_matched_alignment": expected,
                        "alignment_lift": observed - expected,
                    }
                )
        save_checkpoint(pd.DataFrame(race_output), name)
        output.extend(race_output)
    return pd.DataFrame(output)


def make_figures(
    frontier: pd.DataFrame,
    persistence: pd.DataFrame,
    change_points: pd.DataFrame,
    era: pd.DataFrame,
    history: pd.DataFrame,
    targets: pd.DataFrame,
) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    labels = {
        "continuous": "Continuous history PCA",
        "gmm_soft": "Static soft mixture",
        "hmm_hard": "Hard filtered HMM",
        "hmm_soft": "Soft filtered HMM",
        "hybrid": "Switching + residual",
    }
    plotted = (
        frontier.loc[frontier.family.isin(labels)]
        .groupby(["race", "family", "code_channels"], as_index=False)
        .mean(numeric_only=True)
    )
    plotted["representation"] = plotted.family.map(labels)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    for axis, race in zip(axes, RACES, strict=True):
        subset = plotted.query("race == @race")
        sns.lineplot(
            data=subset,
            x="code_channels",
            y="mean_r2",
            hue="representation",
            marker="o",
            ax=axis,
            legend=axis is axes[0],
        )
        context = frontier.query("race == @race and model == 'context'").mean_r2.iloc[0]
        raw = frontier.query("race == @race and model == 'raw_history'").iloc[0]
        axis.axhline(context, color="grey", linestyle="--", linewidth=1)
        axis.scatter(
            raw.code_channels, raw.mean_r2, marker="*", s=150, color="black", label="Raw history"
        )
        axis.set_xscale("symlog", linthresh=1)
        axis.set(title=race, xlabel="representation channels", ylabel="commitment $R^2$")
    axes[0].legend(title="", fontsize=10)
    fig.suptitle("Predictive information retained versus representation complexity", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "temporal_representation_frontier.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    predictive_labels = {
        "predictive_continuous": "Predictive continuous",
        "predictive_gmm_soft": "Predictive static mixture",
        "predictive_hmm_hard": "Predictive hard HMM",
        "predictive_hmm_soft": "Predictive soft HMM",
        "predictive_hybrid": "Predictive switching + residual",
    }
    predictive_plot = (
        frontier.loc[frontier.family.isin(predictive_labels)]
        .groupby(["race", "family", "code_channels"], as_index=False)
        .mean(numeric_only=True)
    )
    predictive_plot["representation"] = predictive_plot.family.map(predictive_labels)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
    for axis, race in zip(axes, RACES, strict=True):
        subset = predictive_plot.query("race == @race")
        sns.lineplot(
            data=subset,
            x="code_channels",
            y="mean_r2",
            hue="representation",
            marker="o",
            ax=axis,
            legend=axis is axes[0],
        )
        context = frontier.query("race == @race and model == 'context'").mean_r2.iloc[0]
        raw = frontier.query("race == @race and model == 'raw_history'").iloc[0]
        axis.axhline(context, color="grey", linestyle="--", linewidth=1)
        axis.axhline(raw.mean_r2, color="black", linestyle=":", linewidth=1)
        axis.set(title=race, xlabel="representation channels", ylabel="commitment $R^2$")
    axes[0].legend(title="", fontsize=9)
    fig.suptitle("Target-aware predictive bottlenecks", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES / "predictive_bottleneck_frontier.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.lineplot(
        data=persistence,
        x="states",
        y="excess_stay",
        hue="race",
        marker="o",
        ax=axes[0],
    )
    axes[0].set(
        title="HMM states persist beyond time marginals",
        xlabel="HMM states",
        ylabel="excess 30-s stay probability",
    )
    sns.lineplot(
        data=change_points.query("scaling == 'time_standard'"),
        x="change_points_per_trajectory",
        y="alignment_lift",
        hue="race",
        marker="o",
        ax=axes[1],
    )
    axes[1].axhline(0, color="grey", linestyle="--", linewidth=1)
    axes[1].set(
        title="Geometric change points are not commitment boundaries",
        xlabel="change points per trajectory",
        ylabel="alignment above time-matched baseline",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "temporal_persistence_change_points.png", dpi=180)
    plt.close(fig)

    era_plot = era.query(
        "model in ['context', 'continuous_d8', 'hmm_hard_k8', 'hmm_soft_k8', 'hybrid_k4_d4', 'raw_history']"
    ).copy()
    era_plot["representation"] = era_plot.model.map(
        {
            "context": "Context",
            "continuous_d8": "Continuous (8)",
            "hmm_hard_k8": "Hard HMM (8)",
            "hmm_soft_k8": "Soft HMM (8)",
            "hybrid_k4_d4": "Hybrid (7)",
            "raw_history": "Raw history",
        }
    )
    history_plot = history.query(
        "model in ['continuous_d8', 'hmm_soft_k8', 'hybrid_k4_d4', 'raw_history']"
    ).copy()
    history_plot["representation"] = history_plot.model.map(
        {
            "continuous_d8": "Continuous (8)",
            "hmm_soft_k8": "Soft HMM (8)",
            "hybrid_k4_d4": "Hybrid (7)",
            "raw_history": "Raw history",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    sns.barplot(data=era_plot, x="representation", y="r2", hue="race", ax=axes[0])
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set(
        title="Direct transfer between 2019 and 2023–24", xlabel="", ylabel="commitment $R^2$"
    )
    sns.lineplot(
        data=history_plot,
        x="history_span_s",
        y="r2",
        hue="representation",
        style="race",
        markers=True,
        ax=axes[1],
    )
    axes[1].set(
        title="Value of explicit recent history",
        xlabel="history span (s)",
        ylabel="commitment $R^2$",
    )
    axes[1].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "temporal_robustness.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    target_models = [
        "context",
        "predictive_hmm_hard_k8",
        "predictive_hmm_soft_k8",
        "predictive_hybrid_k4_d4",
        "predictive_continuous_d8",
        "raw_history",
    ]
    target_labels = {
        "context": "Context",
        "predictive_hmm_hard_k8": "Predictive hard HMM (8)",
        "predictive_hmm_soft_k8": "Predictive soft HMM (8)",
        "predictive_hybrid_k4_d4": "Predictive hybrid (7)",
        "predictive_continuous_d8": "Predictive continuous (8)",
        "raw_history": "Raw history",
    }
    target_summary = (
        targets.loc[targets.model.isin(target_models)]
        .groupby(["target", "model"], as_index=False)
        .r2.mean()
    )
    target_summary["model"] = pd.Categorical(
        target_summary.model, categories=target_models, ordered=True
    )
    heatmap = target_summary.pivot(index="target", columns="model", values="r2")
    heatmap = heatmap.rename(columns=target_labels)
    fig, axis = plt.subplots(figsize=(11, 6.2))
    sns.heatmap(
        heatmap,
        annot=True,
        fmt=".2f",
        cmap="crest",
        vmin=0,
        vmax=max(0.6, float(np.nanmax(heatmap.to_numpy()))),
        ax=axis,
    )
    axis.set(
        title="Held-out prediction of direct future commitments",
        xlabel="history representation",
        ylabel="next-120-second event target",
    )
    axis.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(FIGURES / "commitment_target_prediction.png", dpi=180)
    plt.close(fig)


def _collect_main_checkpoints() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    collections = [[], [], [], []]
    for race in RACES:
        for fold in range(3):
            names = [
                f"main_{race.lower()}_fold{fold}_{kind}"
                for kind in ("scores", "matchups", "targets", "diagnostics")
            ]
            frames = [load_checkpoint(name) for name in names]
            if any(frame is None for frame in frames):
                missing = [name for name, frame in zip(names, frames, strict=True) if frame is None]
                raise RuntimeError(f"missing main checkpoints: {missing}")
            for collection, frame in zip(collections, frames, strict=True):
                collection.append(frame)
    return tuple(pd.concat(parts, ignore_index=True) for parts in collections)


def _collect_continuous_extensions() -> pd.DataFrame:
    frames = []
    for race in RACES:
        for fold in range(3):
            name = f"continuous_extension_{race.lower()}_fold{fold}"
            frame = load_checkpoint(name)
            if frame is None:
                raise RuntimeError(f"missing checkpoint: {name}")
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _collect_predictive_checkpoints() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    collections = [[], [], [], []]
    for race in RACES:
        for fold in range(3):
            names = [
                f"predictive_rrr_{race.lower()}_fold{fold}_{kind}"
                for kind in ("scores", "matchups", "targets", "diagnostics")
            ]
            frames = [load_checkpoint(name) for name in names]
            if any(frame is None for frame in frames):
                missing = [name for name, frame in zip(names, frames, strict=True) if frame is None]
                raise RuntimeError(f"missing predictive checkpoints: {missing}")
            for collection, frame in zip(collections, frames, strict=True):
                collection.append(frame)
    return tuple(pd.concat(parts, ignore_index=True) for parts in collections)


def _collect_race_checkpoints(prefix: str) -> pd.DataFrame:
    frames = []
    for race in RACES:
        name = f"{prefix}_{race.lower()}"
        frame = load_checkpoint(name)
        if frame is None:
            raise RuntimeError(f"missing checkpoint: {name}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def finalize_outputs() -> None:
    sweep, matchups, targets, persistence = _collect_main_checkpoints()
    sweep = pd.concat([sweep, _collect_continuous_extensions()], ignore_index=True)
    sweep = sweep.drop_duplicates(["race", "split", "scaling", "model"], keep="last")
    predictive_sweep, predictive_matchups, predictive_targets, predictive_persistence = (
        _collect_predictive_checkpoints()
    )
    sweep = pd.concat([sweep, predictive_sweep], ignore_index=True)
    matchups = pd.concat([matchups, predictive_matchups], ignore_index=True)
    targets = pd.concat([targets, predictive_targets], ignore_index=True)
    frontier = aggregate_frontier(sweep)
    era = _collect_race_checkpoints("cross_era")
    predictive_era = _collect_race_checkpoints("predictive_cross_era")
    artifact = _collect_race_checkpoints("artifact")
    history = _collect_race_checkpoints("history_span")
    change_points = _collect_race_checkpoints("change_points")
    save_table(sweep, "temporal_representation_sweep.csv")
    save_table(frontier, "temporal_representation_frontier.csv")
    save_table(matchups, "temporal_matchup_robustness.csv")
    save_table(targets, "temporal_target_performance.csv")
    save_table(persistence, "temporal_hmm_persistence.csv")
    save_table(predictive_sweep, "temporal_predictive_sweep.csv")
    save_table(predictive_persistence, "temporal_predictive_hmm_persistence.csv")
    save_table(era, "temporal_cross_era.csv")
    save_table(predictive_era, "temporal_predictive_cross_era.csv")
    save_table(artifact, "temporal_artifact_sensitivity.csv")
    save_table(history, "temporal_history_span.csv")
    save_table(change_points, "temporal_change_points.csv")
    make_figures(frontier, persistence, change_points, era, history, targets)
    manifest = {
        "tables": sorted(path.name for path in TABLES.glob("*.csv")),
        "figures": sorted(path.name for path in FIGURES.glob("*.png")),
    }
    (ROOT / "outputs" / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=(
            "all",
            "main",
            "continuous-extension",
            "predictive-bottleneck",
            "cross-era",
            "predictive-cross-era",
            "sensitivity",
            "change-points",
            "finalize",
        ),
        default="all",
    )
    parser.add_argument("--race", choices=RACES)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2))
    parser.add_argument("--rebuild-checkpoints", action="store_true")
    args = parser.parse_args()
    print("loading compact trajectories", flush=True)
    snapshots = load_shards(ROOT, "snapshots").fillna(0)
    milestones = load_shards(ROOT, "milestones")
    human_snapshots = snapshots.query("corpus == 'human_pro'").copy()
    commitment_events = categorize_commitments(milestones)
    rows = attach_commitment_windows(human_snapshots, commitment_events)
    save_table(
        pd.DataFrame(
            [
                {
                    "target": target,
                    "events": len(commitment_events.query("category == @target")),
                    "future_positive_rate": rows[f"future_{target}"].gt(0).mean(),
                    "mean_future_count": rows[f"future_{target}"].mean(),
                }
                for target in COMMITMENT_TARGETS
            ]
        ),
        "commitment_target_summary.csv",
    )
    races = (args.race,) if args.race else RACES
    rebuild = args.rebuild_checkpoints

    if args.stage in {"all", "main"}:
        print("matched-complexity representation sweep", flush=True)
        main_sweep(
            rows,
            human_snapshots,
            races=races,
            only_fold=args.fold,
            rebuild=rebuild,
        )
        if args.stage == "main":
            return
    if args.stage in {"all", "continuous-extension"}:
        print("continuous frontier extension", flush=True)
        continuous_extension_analysis(
            rows,
            human_snapshots,
            races=races,
            only_fold=args.fold,
            rebuild=rebuild,
        )
        if args.stage == "continuous-extension":
            return
    if args.stage in {"all", "predictive-bottleneck"}:
        print("target-aware predictive bottleneck", flush=True)
        predictive_bottleneck_analysis(
            rows,
            human_snapshots,
            races=races,
            only_fold=args.fold,
            rebuild=rebuild,
        )
        if args.stage == "predictive-bottleneck":
            return
    if args.stage in {"all", "cross-era"}:
        print("cross-era transfer", flush=True)
        cross_era_analysis(rows, human_snapshots, races=races, rebuild=rebuild)
        if args.stage == "cross-era":
            return
    if args.stage in {"all", "predictive-cross-era"}:
        print("target-aware cross-era transfer", flush=True)
        predictive_cross_era_analysis(
            rows,
            human_snapshots,
            races=races,
            rebuild=rebuild,
        )
        if args.stage == "predictive-cross-era":
            return
    if args.stage in {"all", "sensitivity"}:
        print("scaling and history-span sensitivity", flush=True)
        sensitivity_analysis(rows, human_snapshots, races=races, rebuild=rebuild)
        if args.stage == "sensitivity":
            return
    if args.stage in {"all", "change-points"}:
        print("change-point tests", flush=True)
        change_point_analysis(
            rows,
            human_snapshots,
            commitment_events,
            races=races,
            rebuild=rebuild,
        )
        if args.stage == "change-points":
            return
    print("finalizing tables and figures", flush=True)
    finalize_outputs()


if __name__ == "__main__":
    main()
