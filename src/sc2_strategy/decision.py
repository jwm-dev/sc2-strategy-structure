"""Decision-state utilities for joint-player StarCraft II trajectories.

The functions in this module deliberately separate three objects:

* a history available at a cutoff;
* macro commitments selected after that cutoff; and
* later state/consequence variables.

Replay actions are observational.  Nothing here interprets action-conditioned
associations as interventional effects.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .analysis import state_columns
from .temporal import COMMITMENT_TARGETS, fit_temporal_scaler

ACTION_DECISIONS = (
    "expand",
    "production",
    "tech_upgrade",
    "defense",
    "advanced_force",
)

STRATEGIC_STATE_FEATURES = (
    "workers",
    "mineral_rate",
    "gas_rate",
    "minerals_current",
    "gas_current",
    "food_used",
    "food_made",
    "bases",
    "gas_structures",
    "production",
    "tech_structures",
    "defense",
    "upgrades",
    "army_value",
    "economy_value",
    "technology_value",
    "army_entropy",
)

OUTCOME_SOURCE_COLUMNS = [
    "s_workers_active",
    "s_minerals_rate",
    "s_gas_rate",
    "s_minerals_current",
    "s_gas_current",
    "s_food_used",
    "s_food_made",
    "n_bases",
    "n_gas",
    "n_production",
    "n_tech",
    "n_defense",
    "n_upgrades",
    "s_minerals_army",
    "s_gas_army",
    "s_minerals_economy",
    "s_gas_economy",
    "s_minerals_technology",
    "s_gas_technology",
    "army_type_entropy",
    "s_minerals_lost_army",
    "s_gas_lost_army",
    "s_minerals_killed_army",
    "s_gas_killed_army",
    "s_minerals_killed_economy",
    "s_gas_killed_economy",
]

DECISION_HISTORY_EXTRAS = [
    "s_minerals_lost_army",
    "s_gas_lost_army",
    "s_minerals_killed_army",
    "s_gas_killed_army",
    "s_minerals_killed_economy",
    "s_gas_killed_economy",
]


def _signed_log(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def attach_event_window(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    player_column: str,
    start_offset: int,
    end_offset: int,
    prefix: str,
) -> pd.DataFrame:
    """Attach event counts in ``(t + start_offset, t + end_offset]``."""

    output = rows.copy()
    for category in COMMITMENT_TARGETS:
        output[f"{prefix}_{category}"] = 0
    lookup: dict[tuple[str, int, str], np.ndarray] = {}
    for key, group in events.groupby(["game_id", "player_id", "category"], sort=False):
        lookup[key] = np.sort(group.time_s.to_numpy(float))
    for (game_id, player_id), indices in output.groupby(
        ["game_id", player_column], sort=False
    ).groups.items():
        locations = np.asarray(indices, dtype=int)
        times = output.loc[locations, "time_s"].to_numpy(float)
        for category in COMMITMENT_TARGETS:
            event_times = lookup.get((game_id, int(player_id), category))
            if event_times is None:
                continue
            counts = np.searchsorted(
                event_times, times + end_offset, side="right"
            ) - np.searchsorted(event_times, times + start_offset, side="right")
            output.loc[locations, f"{prefix}_{category}"] = counts
    return output


def make_decision_rows(
    snapshots: pd.DataFrame,
    events: pd.DataFrame,
    minimum_time: int = 180,
    maximum_time: int = 480,
    required_future: int = 240,
) -> pd.DataFrame:
    """Create a common, uncensored cohort with both players' event windows."""

    duration = snapshots.time_s / snapshots.time_fraction.replace(0, np.nan)
    rows = snapshots.loc[
        snapshots.time_s.between(minimum_time, maximum_time)
        & duration.ge(snapshots.time_s + required_future)
    ].copy()
    rows = rows.sort_values(["game_id", "player_id", "time_s"]).reset_index(drop=True)
    windows = (
        ("player_id", -120, 0, "own_past120"),
        ("opponent_id", -120, 0, "opp_past120"),
        ("player_id", -10000, 0, "own_pastgame"),
        ("opponent_id", -10000, 0, "opp_pastgame"),
        ("player_id", 0, 30, "own_action30"),
        ("opponent_id", 0, 30, "opp_action30"),
        ("player_id", 0, 60, "own_action60"),
        ("opponent_id", 0, 60, "opp_action60"),
        ("player_id", 0, 120, "own_commit120"),
        ("opponent_id", 0, 120, "opp_commit120"),
        ("player_id", 0, 240, "own_action240"),
        ("opponent_id", 0, 240, "opp_action240"),
        ("opponent_id", 60, 120, "opp_response60_120"),
    )
    for player_column, start, end, prefix in windows:
        rows = attach_event_window(rows, events, player_column, start, end, prefix)
    return rows


def shifted_rows(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    offset: int,
) -> pd.DataFrame:
    """Move cutoff rows forward and refresh the windows needed for history/update tests."""

    output = rows.copy()
    output["time_s"] = output.time_s + offset
    for prefix in ("own_past120", "opp_past120", "own_action30", "opp_action30"):
        stale = [column for column in output if column.startswith(f"{prefix}_")]
        output = output.drop(columns=stale)
    output = attach_event_window(output, events, "player_id", -120, 0, "own_past120")
    output = attach_event_window(output, events, "opponent_id", -120, 0, "opp_past120")
    output = attach_event_window(output, events, "player_id", 0, 30, "own_action30")
    return attach_event_window(output, events, "opponent_id", 0, 30, "opp_action30")


def _snapshot_source(snapshots: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    keys = ["game_id", "player_id", "time_s"]
    available = [column for column in columns if column in snapshots.columns and column not in keys]
    return (
        snapshots[keys + available]
        .drop_duplicates(keys)
        .set_index(keys)
    )


def snapshot_at(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    player_column: str,
    offset: int,
    columns: list[str],
) -> pd.DataFrame:
    source = _snapshot_source(snapshots, columns)
    index = pd.MultiIndex.from_arrays(
        [rows.game_id, rows[player_column], rows.time_s + offset], names=source.index.names
    )
    return source.reindex(index).reindex(columns=columns, fill_value=0).fillna(0).reset_index(
        drop=True
    )


def joint_history_matrix(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    history_span: int = 120,
) -> tuple[np.ndarray, list[str]]:
    """Return both players' log history and their prior commitment counts."""

    columns = state_columns(snapshots) + [
        column for column in DECISION_HISTORY_EXTRAS if column in snapshots.columns
    ]
    source = _snapshot_source(snapshots, columns)
    parts: list[np.ndarray] = []
    names: list[str] = []
    for side, player_column in (("own", "player_id"), ("opp", "opponent_id")):
        for lag in range(0, history_span + 1, 30):
            index = pd.MultiIndex.from_arrays(
                [rows.game_id, rows[player_column], rows.time_s - lag],
                names=source.index.names,
            )
            values = source.reindex(index)[columns].fillna(0).to_numpy(float)
            parts.append(_signed_log(values).astype(np.float32))
            names.extend(f"{side}_lag{lag}:{column}" for column in columns)
        if history_span:
            prior_columns = [f"{side}_past120_{target}" for target in COMMITMENT_TARGETS]
            parts.append(np.log1p(rows[prior_columns].to_numpy(float)).astype(np.float32))
            names.extend(prior_columns)
        cumulative_columns = [f"{side}_pastgame_{target}" for target in COMMITMENT_TARGETS]
        parts.append(np.log1p(rows[cumulative_columns].to_numpy(float)).astype(np.float32))
        names.extend(cumulative_columns)
    return np.concatenate(parts, axis=1), names


def own_history_matrix(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    race: str,
    history_span: int = 120,
) -> tuple[np.ndarray, list[str]]:
    """Reproduce the player-only history used by the previous bottleneck."""

    columns = state_columns(snapshots, race)
    source = _snapshot_source(snapshots.loc[snapshots.race.eq(race)], columns)
    parts: list[np.ndarray] = []
    names: list[str] = []
    for lag in range(0, history_span + 1, 30):
        index = pd.MultiIndex.from_arrays(
            [rows.game_id, rows.player_id, rows.time_s - lag], names=source.index.names
        )
        values = source.reindex(index)[columns].fillna(0).to_numpy(float)
        parts.append(_signed_log(values).astype(np.float32))
        names.extend(f"own_lag{lag}:{column}" for column in columns)
    prior_columns = [f"own_past120_{target}" for target in COMMITMENT_TARGETS]
    parts.append(np.log1p(rows[prior_columns].to_numpy(float)).astype(np.float32))
    names.extend(prior_columns)
    return np.concatenate(parts, axis=1), names


def event_action_matrix(
    rows: pd.DataFrame,
    prefix: str,
) -> tuple[np.ndarray, list[str]]:
    columns = [f"{prefix}_{target}" for target in COMMITMENT_TARGETS]
    return np.log1p(rows[columns].to_numpy(float)), list(COMMITMENT_TARGETS)


def binary_macro_actions(rows: pd.DataFrame, prefix: str = "own_action60") -> np.ndarray:
    """Five compositional binary decisions; no global action taxonomy is implied."""

    def positive(*targets: str) -> np.ndarray:
        columns = [f"{prefix}_{target}" for target in targets]
        return rows[columns].sum(axis=1).gt(0).to_numpy(float)

    return np.column_stack(
        [
            positive("expansion"),
            positive("ground_production", "air_production"),
            positive("tech", "upgrade"),
            positive("defense"),
            positive("advanced_army", "air_army"),
        ]
    )


def _strategic_values(frame: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    def column(name: str) -> np.ndarray:
        return frame.get(name, pd.Series(0.0, index=frame.index)).to_numpy(float)

    values = {
        "workers": column("s_workers_active"),
        "mineral_rate": column("s_minerals_rate"),
        "gas_rate": column("s_gas_rate"),
        "minerals_current": column("s_minerals_current"),
        "gas_current": column("s_gas_current"),
        "food_used": column("s_food_used"),
        "food_made": column("s_food_made"),
        "bases": column("n_bases"),
        "gas_structures": column("n_gas"),
        "production": column("n_production"),
        "tech_structures": column("n_tech"),
        "defense": column("n_defense"),
        "upgrades": column("n_upgrades"),
        "army_value": column("s_minerals_army") + column("s_gas_army"),
        "economy_value": column("s_minerals_economy") + column("s_gas_economy"),
        "technology_value": column("s_minerals_technology")
        + column("s_gas_technology"),
        "army_entropy": column("army_type_entropy"),
    }
    names = list(STRATEGIC_STATE_FEATURES)
    return np.column_stack([_signed_log(values[name]) for name in names]), names


def _cumulative_values(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    def column(name: str) -> np.ndarray:
        return frame.get(name, pd.Series(0.0, index=frame.index)).to_numpy(float)

    return {
        "army_lost": column("s_minerals_lost_army") + column("s_gas_lost_army"),
        "army_killed": column("s_minerals_killed_army") + column("s_gas_killed_army"),
        "economy_killed": column("s_minerals_killed_economy")
        + column("s_gas_killed_economy"),
    }


def transition_targets(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
    horizon: int,
) -> tuple[np.ndarray, list[str]]:
    """Next joint strategic state plus interval combat consequences."""

    columns = OUTCOME_SOURCE_COLUMNS
    own_now = snapshot_at(rows, snapshots, "player_id", 0, columns)
    opp_now = snapshot_at(rows, snapshots, "opponent_id", 0, columns)
    own_next = snapshot_at(rows, snapshots, "player_id", horizon, columns)
    opp_next = snapshot_at(rows, snapshots, "opponent_id", horizon, columns)
    own_state, state_names = _strategic_values(own_next)
    opp_state, _ = _strategic_values(opp_next)
    parts = [own_state, opp_state]
    names = [f"own_{name}" for name in state_names] + [f"opp_{name}" for name in state_names]
    for side, current, future in (
        ("own", own_now, own_next),
        ("opp", opp_now, opp_next),
    ):
        current_values = _cumulative_values(current)
        future_values = _cumulative_values(future)
        for name in ("army_lost", "army_killed", "economy_killed"):
            delta = np.maximum(0, future_values[name] - current_values[name])
            parts.append(np.log1p(delta)[:, None])
            names.append(f"{side}_{name}_delta")
    return np.concatenate(parts, axis=1), names


def decision_outcomes(
    rows: pd.DataFrame,
    snapshots: pd.DataFrame,
) -> tuple[np.ndarray, list[str], list[int]]:
    """Opponent response and multi-horizon consequences for observational Q tests."""

    columns = OUTCOME_SOURCE_COLUMNS
    own_now = snapshot_at(rows, snapshots, "player_id", 0, columns)
    opp_now = snapshot_at(rows, snapshots, "opponent_id", 0, columns)
    parts = [
        np.log1p(
            rows[
                [f"opp_response60_120_{target}" for target in COMMITMENT_TARGETS]
            ].to_numpy(float)
        )
    ]
    names = [f"opponent_response_{target}" for target in COMMITMENT_TARGETS]
    utility_indices: list[int] = []

    def raw(frame: pd.DataFrame, name: str) -> np.ndarray:
        return frame.get(name, pd.Series(0.0, index=frame.index)).to_numpy(float)

    def value(frame: pd.DataFrame, family: str) -> np.ndarray:
        return raw(frame, f"s_minerals_{family}") + raw(frame, f"s_gas_{family}")

    for horizon in (120, 240):
        own_future = snapshot_at(rows, snapshots, "player_id", horizon, columns)
        opp_future = snapshot_at(rows, snapshots, "opponent_id", horizon, columns)
        own_now_cumulative = _cumulative_values(own_now)
        opp_now_cumulative = _cumulative_values(opp_now)
        own_future_cumulative = _cumulative_values(own_future)
        opp_future_cumulative = _cumulative_values(opp_future)
        initial_army_advantage = value(own_now, "army") - value(opp_now, "army")
        future_army_advantage = value(own_future, "army") - value(opp_future, "army")
        initial_total_advantage = sum(
            value(own_now, family) - value(opp_now, family)
            for family in ("army", "economy", "technology")
        )
        future_total_advantage = sum(
            value(own_future, family) - value(opp_future, family)
            for family in ("army", "economy", "technology")
        )
        worker_change = (
            raw(own_future, "s_workers_active")
            - raw(opp_future, "s_workers_active")
            - raw(own_now, "s_workers_active")
            + raw(opp_now, "s_workers_active")
        )
        base_change = (
            raw(own_future, "n_bases")
            - raw(opp_future, "n_bases")
            - raw(own_now, "n_bases")
            + raw(opp_now, "n_bases")
        )
        own_losses = own_future_cumulative["army_lost"] - own_now_cumulative["army_lost"]
        opp_losses = opp_future_cumulative["army_lost"] - opp_now_cumulative["army_lost"]
        own_economy_damage = (
            own_future_cumulative["economy_killed"]
            - own_now_cumulative["economy_killed"]
        )
        opp_economy_damage = (
            opp_future_cumulative["economy_killed"]
            - opp_now_cumulative["economy_killed"]
        )
        block = np.column_stack(
            [
                _signed_log(future_army_advantage - initial_army_advantage),
                _signed_log(future_total_advantage - initial_total_advantage),
                _signed_log(worker_change),
                _signed_log(base_change),
                _signed_log(opp_losses - own_losses),
                _signed_log(own_economy_damage - opp_economy_damage),
            ]
        )
        start = sum(part.shape[1] for part in parts)
        if horizon == 240:
            utility_indices.extend(range(start, start + block.shape[1]))
        parts.append(block)
        names.extend(
            [
                f"h{horizon}_army_advantage_change",
                f"h{horizon}_total_advantage_change",
                f"h{horizon}_worker_advantage_change",
                f"h{horizon}_base_advantage_change",
                f"h{horizon}_army_trade",
                f"h{horizon}_economy_damage_trade",
            ]
        )
    utility_indices.append(sum(part.shape[1] for part in parts))
    parts.append(rows.won.astype(float).to_numpy()[:, None])
    names.append("eventual_win")
    return np.concatenate(parts, axis=1), names, utility_indices


@dataclass
class _HistoryHead:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        coefficients = np.atleast_2d(self.coefficients)
        return ((X - self.mean) / self.scale) @ coefficients.T


def _fit_history_head(
    X: np.ndarray,
    context: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
) -> _HistoryHead:
    if mask is None:
        mask = np.ones(len(X), dtype=bool)
    design = np.c_[context[mask], X[mask]]
    scaler = StandardScaler().fit(design)
    target_scaler = StandardScaler().fit(targets[mask])
    model = Ridge(alpha=10).fit(scaler.transform(design), target_scaler.transform(targets[mask]))
    start = context.shape[1]
    return _HistoryHead(
        mean=scaler.mean_[start:],
        scale=scaler.scale_[start:],
        coefficients=np.atleast_2d(model.coef_)[:, start:],
    )


class PredictiveCodeEncoder:
    """Training-fold-only linear predictive signature followed by PCA."""

    def __init__(self, maximum_dimensions: int, base_components: int | None = None):
        self.maximum_dimensions = maximum_dimensions
        self.base_components = base_components
        self.clip_standard_deviations = 8.0

    def fit(
        self,
        X: np.ndarray,
        times: np.ndarray,
        context: np.ndarray,
        targets: np.ndarray,
    ) -> PredictiveCodeEncoder:
        self.history_scaler_ = fit_temporal_scaler(X, times, "time_standard")
        scaled = np.clip(
            self.history_scaler_.transform(X, times),
            -self.clip_standard_deviations,
            self.clip_standard_deviations,
        )
        self.keep_ = np.nanstd(scaled, axis=0) > 1e-8
        scaled = scaled[:, self.keep_]
        self.base_pca_ = None
        if self.base_components is not None and scaled.shape[1] > self.base_components:
            self.base_pca_ = PCA(
                n_components=self.base_components,
                svd_solver="randomized",
                random_state=137,
            ).fit(scaled)
            scaled = self.base_pca_.transform(scaled)
        self.head_ = _fit_history_head(scaled, context, targets)
        signature = self.head_.transform(scaled)
        maximum = min(
            self.maximum_dimensions,
            signature.shape[1],
            max(1, np.linalg.matrix_rank(signature)),
        )
        self.signature_scaler_ = StandardScaler().fit(signature)
        self.pca_ = PCA(n_components=maximum, random_state=139).fit(
            self.signature_scaler_.transform(signature)
        )
        return self

    def scaled_history(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        scaled = self.history_scaler_.transform(X, times)
        return np.clip(
            scaled, -self.clip_standard_deviations, self.clip_standard_deviations
        )[:, self.keep_]

    def _base(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        scaled = self.scaled_history(X, times)
        return self.base_pca_.transform(scaled) if self.base_pca_ is not None else scaled

    def transform(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        signature = self.head_.transform(self._base(X, times))
        return self.pca_.transform(self.signature_scaler_.transform(signature))


class DecisionCodeEncoder:
    """Predictive-state signature with behavior and action-conditional heads.

    The conditional heads describe associations under the observed behavior policy.
    They are included to preserve potentially decision-relevant distinctions, not to
    estimate causal counterfactuals.
    """

    def __init__(self, maximum_dimensions: int = 32, base_components: int = 128):
        self.maximum_dimensions = maximum_dimensions
        self.base_components = base_components
        self.clip_standard_deviations = 8.0

    def fit(
        self,
        X: np.ndarray,
        times: np.ndarray,
        context: np.ndarray,
        future_signature: np.ndarray,
        actions: np.ndarray,
        utility_targets: np.ndarray,
    ) -> DecisionCodeEncoder:
        self.history_scaler_ = fit_temporal_scaler(X, times, "time_standard")
        scaled = np.clip(
            self.history_scaler_.transform(X, times),
            -self.clip_standard_deviations,
            self.clip_standard_deviations,
        )
        self.keep_ = np.nanstd(scaled, axis=0) > 1e-8
        scaled = scaled[:, self.keep_]
        components = min(self.base_components, scaled.shape[1], max(1, len(scaled) - 1))
        self.base_pca_ = PCA(
            n_components=components,
            svd_solver="randomized",
            random_state=149,
        ).fit(scaled)
        base = self.base_pca_.transform(scaled)
        self.heads_: list[_HistoryHead] = [
            _fit_history_head(base, context, future_signature),
            _fit_history_head(base, context, actions),
        ]
        for action_index in range(actions.shape[1]):
            for action_value in (0.0, 1.0):
                mask = actions[:, action_index] == action_value
                if mask.sum() >= 200:
                    self.heads_.append(
                        _fit_history_head(base, context, utility_targets, mask=mask)
                    )
        signature = np.concatenate([head.transform(base) for head in self.heads_], axis=1)
        self.signature_scaler_ = StandardScaler().fit(signature)
        standardized = self.signature_scaler_.transform(signature)
        maximum = min(
            self.maximum_dimensions,
            standardized.shape[1],
            max(1, np.linalg.matrix_rank(standardized)),
        )
        self.pca_ = PCA(n_components=maximum, random_state=151).fit(standardized)
        return self

    def scaled_history(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        scaled = self.history_scaler_.transform(X, times)
        return np.clip(
            scaled, -self.clip_standard_deviations, self.clip_standard_deviations
        )[:, self.keep_]

    def transform(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        scaled = self.scaled_history(X, times)
        base = self.base_pca_.transform(scaled)
        signature = np.concatenate([head.transform(base) for head in self.heads_], axis=1)
        return self.pca_.transform(self.signature_scaler_.transform(signature))

    def base_history(self, X: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Return the regularized general-history reference before target-specific heads."""

        return self.base_pca_.transform(self.scaled_history(X, times))


def entropy_bits(labels: np.ndarray) -> float:
    symbols = np.asarray(labels)
    if symbols.ndim == 1:
        symbols = symbols[:, None]
    _, counts = np.unique(symbols, axis=0, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def conditional_entropy_bits(current: np.ndarray, previous: np.ndarray) -> float:
    """Empirical H(current | previous), treating vector rows as symbols."""

    current_symbols = np.asarray(current)
    previous_symbols = np.asarray(previous)
    if current_symbols.ndim == 1:
        current_symbols = current_symbols[:, None]
    if previous_symbols.ndim == 1:
        previous_symbols = previous_symbols[:, None]
    joint = np.concatenate([previous_symbols, current_symbols], axis=1)
    return max(0.0, entropy_bits(joint) - entropy_bits(previous_symbols))


def gaussian_channel_noise(rate_bits: float, dimensions: int) -> float:
    """Noise SD for a unit-variance Gaussian channel with the stated total rate."""

    if rate_bits <= 0:
        return math.inf
    snr = 2 ** (2 * rate_bits / dimensions) - 1
    return float(1 / math.sqrt(max(snr, 1e-12)))
