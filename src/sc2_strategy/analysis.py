"""Reusable statistical helpers for the empirical strategy-structure study."""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

MACRO_FEATURES = [
    "s_workers_active",
    "s_minerals_rate",
    "s_gas_rate",
    "s_minerals_current",
    "s_gas_current",
    "s_food_used",
    "s_food_made",
    "s_minerals_army",
    "s_gas_army",
    "s_minerals_economy",
    "s_gas_economy",
    "s_minerals_technology",
    "s_gas_technology",
    "s_minerals_progress_army",
    "s_gas_progress_army",
    "s_minerals_progress_economy",
    "s_gas_progress_economy",
    "s_minerals_progress_technology",
    "s_gas_progress_technology",
    "n_bases",
    "n_gas",
    "n_production",
    "n_tech",
    "n_defense",
    "n_upgrades",
    "army_type_entropy",
]

MECHANICAL_FEATURES = [
    "a_cmd_cum",
    "a_camera_cum",
    "a_selection_cum",
    "a_control_group_cum",
    "a_camera_distance_cum",
]

ARMY_TYPES = {
    "Terran": [
        "marine",
        "marauder",
        "reaper",
        "ghost",
        "hellion",
        "hellbat",
        "widowmine",
        "cyclone",
        "siegetank",
        "thor",
        "viking",
        "medivac",
        "liberator",
        "raven",
        "banshee",
        "battlecruiser",
    ],
    "Protoss": [
        "zealot",
        "stalker",
        "sentry",
        "adept",
        "hightemplar",
        "darktemplar",
        "archon",
        "observer",
        "warpprism",
        "immortal",
        "colossus",
        "disruptor",
        "phoenix",
        "voidray",
        "oracle",
        "carrier",
        "tempest",
        "mothership",
    ],
    "Zerg": [
        "queen",
        "zergling",
        "baneling",
        "roach",
        "ravager",
        "hydralisk",
        "lurkermp",
        "infestor",
        "swarmhostmp",
        "ultralisk",
        "mutalisk",
        "corruptor",
        "broodlord",
        "viper",
        "overseer",
        "overlordtransport",
    ],
}


def load_shards(root: Path, table: str) -> pd.DataFrame:
    paths = sorted(glob.glob(str(root / "data" / "processed" / "shards" / table / "*.parquet")))
    if not paths:
        raise FileNotFoundError(table)
    return pd.concat((pd.read_parquet(path) for path in paths), ignore_index=True, sort=False)


def army_columns(frame: pd.DataFrame, race: str | None = None) -> list[str]:
    names = (
        ARMY_TYPES[race] if race else [item for values in ARMY_TYPES.values() for item in values]
    )
    return [f"u_{name}" for name in names if f"u_{name}" in frame.columns]


def state_columns(frame: pd.DataFrame, race: str | None = None) -> list[str]:
    return [column for column in MACRO_FEATURES if column in frame.columns] + army_columns(
        frame, race
    )


def signed_log_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray:
    values = frame.reindex(columns=columns, fill_value=0).fillna(0).to_numpy(dtype=float)
    return np.sign(values) * np.log1p(np.abs(values))


def nonconstant(X_train: np.ndarray, X_test: np.ndarray | None = None):
    keep = np.nanstd(X_train, axis=0) > 1e-8
    if X_test is None:
        return X_train[:, keep], keep
    return X_train[:, keep], X_test[:, keep], keep


def pca_summary(X: np.ndarray) -> tuple[PCA, dict[str, float]]:
    X, _ = nonconstant(X)
    scaled = StandardScaler().fit_transform(X)
    pca = PCA().fit(scaled)
    cumulative = pca.explained_variance_ratio_.cumsum()
    eigenvalues = pca.explained_variance_
    participation = float(eigenvalues.sum() ** 2 / np.square(eigenvalues).sum())
    return pca, {
        "n_features": X.shape[1],
        "n80": int(np.searchsorted(cumulative, 0.80) + 1),
        "n90": int(np.searchsorted(cumulative, 0.90) + 1),
        "pc1_variance": float(pca.explained_variance_ratio_[0]),
        "pc2_variance": float(pca.explained_variance_ratio_[1]),
        "participation_ratio": participation,
    }


def cluster_diagnostics(
    X: np.ndarray,
    seed: int = 7,
    k_values: range = range(2, 9),
    bootstrap_repeats: int = 12,
    null_repeats: int = 8,
) -> dict[str, float]:
    X, _ = nonconstant(X)
    scaled = StandardScaler().fit_transform(X)
    # Work in the empirical PCA basis so the Gaussian null has identical covariance.
    pca = PCA().fit(scaled)
    Z = pca.transform(scaled)
    rng = np.random.default_rng(seed)
    observed = {}
    labels = {}
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        labels[k] = model.labels_
        observed[k] = silhouette_score(
            Z, model.labels_, sample_size=min(5000, len(Z)), random_state=seed
        )
    best_k = max(observed, key=observed.get)

    bootstrap_labels = []
    for repeat in range(bootstrap_repeats):
        sample = rng.choice(len(Z), size=int(0.8 * len(Z)), replace=True)
        model = KMeans(n_clusters=best_k, n_init=10, random_state=seed + repeat).fit(Z[sample])
        bootstrap_labels.append(model.predict(Z))
    stability = np.mean(
        [
            adjusted_rand_score(bootstrap_labels[i], bootstrap_labels[j])
            for i in range(len(bootstrap_labels))
            for j in range(i)
        ]
    )

    std = np.sqrt(np.maximum(pca.explained_variance_, 1e-12))
    null_best = []
    for repeat in range(null_repeats):
        null = rng.normal(size=Z.shape) * std
        scores = []
        for k in k_values:
            model = KMeans(n_clusters=k, n_init=10, random_state=seed + repeat).fit(null)
            scores.append(
                silhouette_score(
                    null, model.labels_, sample_size=min(5000, len(null)), random_state=seed
                )
            )
        null_best.append(max(scores))
    return {
        "n": len(Z),
        "dimensions": Z.shape[1],
        "best_k": best_k,
        "silhouette": observed[best_k],
        "null_silhouette_mean": float(np.mean(null_best)),
        "null_silhouette_p95": float(np.quantile(null_best, 0.95)),
        "silhouette_excess": float(observed[best_k] - np.mean(null_best)),
        "bootstrap_ari": float(stability),
    }


def add_investment_channels(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["army_value"] = frame["s_minerals_army"].clip(lower=0) + frame["s_gas_army"].clip(lower=0)
    frame["economy_value"] = frame["s_minerals_economy"].clip(lower=0) + frame[
        "s_gas_economy"
    ].clip(lower=0)
    frame["technology_value"] = frame["s_minerals_technology"].clip(lower=0) + frame[
        "s_gas_technology"
    ].clip(lower=0)
    return frame
