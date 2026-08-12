"""Causal temporal representations and event-commitment targets for SC2 trajectories."""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from sklearn.decomposition import PCA

from .analysis import ARMY_TYPES, state_columns
from .features import DEFENSE, GAS, TECH, TOWNHALLS

COMMITMENT_TARGETS = [
    "expansion",
    "gas",
    "ground_production",
    "air_production",
    "tech",
    "defense",
    "upgrade",
    "core_army",
    "advanced_army",
    "air_army",
]

GROUND_PRODUCTION = {
    "Barracks",
    "Factory",
    "Gateway",
    "RoboticsFacility",
}
AIR_PRODUCTION = {"Starport", "Stargate"}

AIR_ARMY = {
    "Terran": {"viking", "medivac", "liberator", "raven", "banshee", "battlecruiser"},
    "Protoss": {"phoenix", "voidray", "oracle", "carrier", "tempest", "mothership"},
    "Zerg": {"mutalisk", "corruptor", "broodlord", "viper"},
}
ADVANCED_ARMY = {
    "Terran": {"ghost", "cyclone", "siegetank", "thor"},
    "Protoss": {
        "hightemplar",
        "darktemplar",
        "archon",
        "immortal",
        "colossus",
        "disruptor",
    },
    "Zerg": {"hydralisk", "lurkermp", "infestor", "swarmhostmp", "ultralisk"},
}


def _unit_key(item: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", item.lower())


def categorize_commitments(milestones: pd.DataFrame) -> pd.DataFrame:
    """Select direct future commitments and map them to comparable strategic channels.

    Building ``start`` events are true construction starts. Upgrade tracker events are
    completions because the replay protocol does not expose their start uniformly. Army
    production uses the first consistent tracker event by race: ``start`` for Protoss and
    ``born`` for Terran/Zerg. Models are fit separately by race, so the timing convention is
    never compared across races.
    """

    frame = milestones.loc[milestones.kind.isin(["start", "born", "upgrade"])].copy()
    category = pd.Series(pd.NA, index=frame.index, dtype="string")

    category.loc[frame.kind.eq("upgrade")] = "upgrade"
    starts = frame.kind.eq("start")
    category.loc[starts & frame.item.isin(TOWNHALLS)] = "expansion"
    category.loc[starts & frame.item.isin(GAS)] = "gas"
    category.loc[starts & frame.item.isin(GROUND_PRODUCTION)] = "ground_production"
    category.loc[starts & frame.item.isin(AIR_PRODUCTION)] = "air_production"
    category.loc[starts & frame.item.isin(DEFENSE)] = "defense"
    category.loc[starts & frame.item.isin(TECH)] = "tech"

    keys = frame.item.map(_unit_key)
    for race in ARMY_TYPES:
        preferred = "start" if race == "Protoss" else "born"
        army_mask = frame.race.eq(race) & frame.kind.eq(preferred) & keys.isin(ARMY_TYPES[race])
        air = army_mask & keys.isin(AIR_ARMY[race])
        advanced = army_mask & keys.isin(ADVANCED_ARMY[race])
        category.loc[air] = "air_army"
        category.loc[advanced] = "advanced_army"
        category.loc[army_mask & ~air & ~advanced] = "core_army"

    frame["category"] = category
    return frame.loc[frame.category.notna()].reset_index(drop=True)


def attach_commitment_windows(
    snapshots: pd.DataFrame,
    events: pd.DataFrame,
    past_horizon: int = 120,
    future_horizon: int = 120,
    minimum_time: int = 180,
    maximum_time: int = 600,
) -> pd.DataFrame:
    """Attach causal past and uncensored future event counts to snapshot rows."""

    duration = snapshots.time_s / snapshots.time_fraction.replace(0, np.nan)
    rows = snapshots.loc[
        snapshots.time_s.between(minimum_time, maximum_time)
        & duration.ge(snapshots.time_s + future_horizon)
    ].copy()
    rows = rows.sort_values(["game_id", "player_id", "time_s"]).reset_index(drop=True)
    for category in COMMITMENT_TARGETS:
        rows[f"past_{category}"] = 0
        rows[f"future_{category}"] = 0

    event_lookup: dict[tuple[str, int, str], np.ndarray] = {}
    for key, group in events.groupby(["game_id", "player_id", "category"], sort=False):
        event_lookup[key] = np.sort(group.time_s.to_numpy(float))

    for (game_id, player_id), indices in rows.groupby(["game_id", "player_id"]).groups.items():
        locations = np.asarray(indices, dtype=int)
        times = rows.loc[locations, "time_s"].to_numpy(float)
        for category in COMMITMENT_TARGETS:
            event_times = event_lookup.get((game_id, player_id, category))
            if event_times is None:
                continue
            past = np.searchsorted(event_times, times, side="right") - np.searchsorted(
                event_times, times - past_horizon, side="right"
            )
            future = np.searchsorted(
                event_times, times + future_horizon, side="right"
            ) - np.searchsorted(event_times, times, side="right")
            rows.loc[locations, f"past_{category}"] = past
            rows.loc[locations, f"future_{category}"] = future
    return rows


def history_matrix(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    race: str,
    history_span: int = 120,
) -> tuple[np.ndarray, list[str]]:
    """Construct a causal lag-stack from exactly the information available at each cutoff."""

    columns = state_columns(snapshots, race)
    source = snapshots.loc[snapshots.race.eq(race), ["game_id", "player_id", "time_s"] + columns]
    source = source.drop_duplicates(["game_id", "player_id", "time_s"]).set_index(
        ["game_id", "player_id", "time_s"]
    )
    parts = []
    names = []
    for lag in range(0, history_span + 1, 30):
        index = pd.MultiIndex.from_arrays(
            [rows.game_id, rows.player_id, rows.time_s - lag], names=source.index.names
        )
        values = source.reindex(index)[columns].fillna(0).to_numpy(float)
        values = np.sign(values) * np.log1p(np.abs(values))
        parts.append(values)
        names.extend([f"lag{lag}:{column}" for column in columns])
    if history_span:
        past_columns = [f"past_{target}" for target in COMMITMENT_TARGETS]
        past = np.log1p(rows[past_columns].to_numpy(float))
        parts.append(past)
        names.extend(past_columns)
    return np.concatenate(parts, axis=1), names


@dataclass
class TemporalScaler:
    mode: str
    global_center: np.ndarray
    global_scale: np.ndarray
    time_parameters: dict[int, tuple[np.ndarray, np.ndarray]]

    def transform(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        if self.mode == "global_standard":
            return (X - self.global_center) / self.global_scale
        transformed = np.empty_like(X, dtype=float)
        for time_s in np.unique(times):
            mask = times == time_s
            center, scale = self.time_parameters.get(
                int(time_s), (self.global_center, self.global_scale)
            )
            transformed[mask] = (X[mask] - center) / scale
        return transformed


def fit_temporal_scaler(X: np.ndarray, times: np.ndarray, mode: str) -> TemporalScaler:
    """Fit global or per-time standard/robust scaling using training rows only."""

    if mode not in {"global_standard", "time_standard", "time_robust"}:
        raise ValueError(mode)

    def parameters(values: np.ndarray, robust: bool) -> tuple[np.ndarray, np.ndarray]:
        if robust:
            center = np.nanmedian(values, axis=0)
            q25, q75 = np.nanpercentile(values, [25, 75], axis=0)
            scale = (q75 - q25) / 1.349
            fallback = np.nanstd(values, axis=0)
            scale = np.where(scale > 1e-6, scale, fallback)
        else:
            center = np.nanmean(values, axis=0)
            scale = np.nanstd(values, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
        center = np.where(np.isfinite(center), center, 0.0)
        return center, scale

    robust = mode == "time_robust"
    global_center, global_scale = parameters(X, robust)
    time_parameters = {}
    if mode != "global_standard":
        for time_s in np.unique(times):
            time_parameters[int(time_s)] = parameters(X[times == time_s], robust)
    return TemporalScaler(mode, global_center, global_scale, time_parameters)


def sequence_order(frame: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Return a row order and lengths accepted by temporal estimators."""

    ordered = frame.assign(_position=np.arange(len(frame))).sort_values(
        ["game_id", "player_id", "time_s"]
    )
    lengths = ordered.groupby(["game_id", "player_id"], sort=False).size().astype(int).tolist()
    return ordered["_position"].to_numpy(int), lengths


def fit_history_pca(X: np.ndarray, maximum_components: int = 32) -> PCA:
    components = min(maximum_components, X.shape[1], max(1, X.shape[0] - 1))
    return PCA(n_components=components, svd_solver="randomized", random_state=17).fit(X)


def fit_best_hmm(
    Z: np.ndarray,
    lengths: list[int],
    states: int,
    seed: int,
    restarts: int = 2,
) -> GaussianHMM:
    """Fit a diagonal Gaussian HMM and keep the highest-likelihood restart."""

    best_model = None
    best_score = -np.inf
    for restart in range(restarts):
        model = GaussianHMM(
            n_components=states,
            covariance_type="diag",
            n_iter=125,
            tol=1e-3,
            min_covar=1e-3,
            random_state=seed + 101 * restart,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(Z, lengths)
            score = model.score(Z, lengths)
        if np.isfinite(score) and score > best_score:
            best_model, best_score = model, score
    if best_model is None:
        raise RuntimeError(f"all HMM restarts failed for K={states}")
    return best_model


def causal_hmm_probabilities(model: GaussianHMM, Z: np.ndarray, lengths: list[int]) -> np.ndarray:
    """Compute filtering posteriors p(s_t | x_1:t), never forward-backward smoothing."""

    log_emission = model._compute_log_likelihood(Z)
    log_start = np.log(np.maximum(model.startprob_, 1e-300))
    log_transition = np.log(np.maximum(model.transmat_, 1e-300))
    output = np.empty((len(Z), model.n_components), dtype=float)
    offset = 0
    for length in lengths:
        alpha = log_start + log_emission[offset]
        alpha -= logsumexp(alpha)
        output[offset] = np.exp(alpha)
        for local in range(1, length):
            index = offset + local
            alpha = logsumexp(alpha[:, None] + log_transition, axis=0) + log_emission[index]
            alpha -= logsumexp(alpha)
            output[index] = np.exp(alpha)
        offset += length
    return output


def restore_order(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    restored = np.empty_like(values)
    restored[order] = values
    return restored


def hard_code(probabilities: np.ndarray) -> np.ndarray:
    labels = probabilities.argmax(axis=1)
    encoded = np.eye(probabilities.shape[1], dtype=float)[labels]
    return encoded[:, :-1]


def soft_code(probabilities: np.ndarray) -> np.ndarray:
    return probabilities[:, :-1]


def hybrid_residual(Z: np.ndarray, probabilities: np.ndarray, model: GaussianHMM) -> np.ndarray:
    return Z - probabilities @ model.means_


def effective_state_count(probabilities: np.ndarray) -> float:
    occupancy = probabilities.mean(axis=0)
    occupancy = occupancy[occupancy > 0]
    return float(np.exp(-np.sum(occupancy * np.log(occupancy))))


def persistence_summary(frame: pd.DataFrame, probabilities: np.ndarray) -> dict[str, float]:
    """Measure temporal persistence beyond time-conditioned marginal state frequencies."""

    labels = probabilities.argmax(axis=1)
    work = frame[["game_id", "player_id", "time_s"]].copy()
    work["state"] = labels
    stays = []
    run_lengths = []
    transitions = []
    for _, group in work.sort_values("time_s").groupby(["game_id", "player_id"]):
        sequence = group.state.to_numpy(int)
        if len(sequence) < 2:
            continue
        stays.extend(sequence[1:] == sequence[:-1])
        transitions.append(len(sequence) - 1)
        run = 1
        for current, previous in zip(sequence[1:], sequence[:-1]):
            if current == previous:
                run += 1
            else:
                run_lengths.append(run * 30)
                run = 1
        run_lengths.append(run * 30)

    expected_terms = []
    for time_s in sorted(work.time_s.unique())[:-1]:
        current = work.loc[work.time_s.eq(time_s), "state"].value_counts(normalize=True)
        following = work.loc[work.time_s.eq(time_s + 30), "state"].value_counts(normalize=True)
        expected_terms.append(
            sum(
                current.get(state, 0.0) * following.get(state, 0.0)
                for state in range(probabilities.shape[1])
            )
        )
    observed = float(np.mean(stays)) if stays else math.nan
    expected = float(np.mean(expected_terms)) if expected_terms else math.nan
    total_minutes = max(1e-9, sum(transitions) * 0.5)
    return {
        "stay_probability": observed,
        "time_marginal_stay": expected,
        "excess_stay": observed - expected,
        "median_dwell_s": float(np.median(run_lengths)) if run_lengths else math.nan,
        "p90_dwell_s": float(np.quantile(run_lengths, 0.9)) if run_lengths else math.nan,
        "switches_per_minute": float((len(stays) - np.sum(stays)) / total_minutes),
        "effective_states": effective_state_count(probabilities),
    }
