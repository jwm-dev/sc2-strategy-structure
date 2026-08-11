"""Run the discriminating statistical analyses and generate final tables/figures."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sc2_strategy.analysis import (
    MECHANICAL_FEATURES,
    add_investment_channels,
    cluster_diagnostics,
    load_shards,
    nonconstant,
    pca_summary,
    signed_log_matrix,
    state_columns,
)

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
RACES = ("Terran", "Protoss", "Zerg")


def save_table(frame: pd.DataFrame, name: str) -> None:
    frame.to_csv(TABLES / name, index=False, float_format="%.6f")


def corpus_summary(games: pd.DataFrame, players: pd.DataFrame, snapshots: pd.DataFrame) -> None:
    analytic_games = set(snapshots.game_id.unique())
    rows = []
    for (corpus, year), group in games.groupby(["corpus", "year"]):
        rows.append(
            {
                "corpus": corpus,
                "year": year,
                "valid_1v1_games": len(group),
                "analytic_games": group.game_id.isin(analytic_games).sum(),
                "players": players.loc[players.game_id.isin(group.game_id), "nickname"].nunique(),
                "median_duration_s": group.duration_s.median(),
            }
        )
    save_table(pd.DataFrame(rows), "corpus_summary.csv")


def dimensionality_and_clusters(snapshots: pd.DataFrame) -> None:
    human = snapshots.query("corpus == 'human_pro'")
    dimensionality = []
    loadings = []
    clusters = []
    for period, years in (("2019", [2019]), ("recent", [2023, 2024])):
        for time_s in (240, 360, 480):
            for race in RACES:
                subset = human.loc[
                    human.year.isin(years) & (human.time_s == time_s) & (human.race == race)
                ]
                columns = state_columns(subset, race)
                X = signed_log_matrix(subset, columns)
                X, keep = nonconstant(X)
                kept_columns = np.asarray(columns)[keep]
                pca, summary = pca_summary(X)
                dimensionality.append(
                    {"period": period, "time_s": time_s, "race": race, "n": len(subset)} | summary
                )
                for pc in range(min(3, len(pca.components_))):
                    order = np.argsort(np.abs(pca.components_[pc]))[::-1][:8]
                    for rank, index in enumerate(order, start=1):
                        loadings.append(
                            {
                                "period": period,
                                "time_s": time_s,
                                "race": race,
                                "pc": pc + 1,
                                "rank": rank,
                                "feature": kept_columns[index],
                                "loading": pca.components_[pc, index],
                            }
                        )
                if time_s == 360:
                    clusters.append(
                        {"period": period, "time_s": time_s, "race": race} | cluster_diagnostics(X)
                    )
    dim = pd.DataFrame(dimensionality)
    save_table(dim, "dimensionality.csv")
    save_table(pd.DataFrame(loadings), "pca_loadings.csv")
    save_table(pd.DataFrame(clusters), "clusterability.csv")

    matchup_clusters = []
    matchup_profiles = []
    recent_six = human.query("year >= 2023 and time_s == 360")
    for race in RACES:
        for opponent_race in RACES:
            subset = recent_six.query("race == @race and opponent_race == @opponent_race")
            if len(subset) < 100:
                continue
            columns = state_columns(subset, race)
            raw = signed_log_matrix(subset, columns)
            matchup_clusters.append(
                {"race": race, "opponent_race": opponent_race}
                | cluster_diagnostics(raw, bootstrap_repeats=8, null_repeats=5)
            )
            keep = raw.std(axis=0) > 1e-8
            scaled = StandardScaler().fit_transform(raw[:, keep])
            labels = KMeans(n_clusters=2, n_init=30, random_state=7).fit_predict(scaled)
            profiled = subset.assign(
                cluster=labels,
                duration_estimate_s=subset.time_s / subset.time_fraction,
            )
            for cluster_id, cluster_rows in profiled.groupby("cluster"):
                matchup_profiles.append(
                    {
                        "race": race,
                        "opponent_race": opponent_race,
                        "cluster": cluster_id,
                        "n": len(cluster_rows),
                        "share": len(cluster_rows) / len(subset),
                        "win_rate": cluster_rows.won.mean(),
                        "mean_duration_s": cluster_rows.duration_estimate_s.mean(),
                        "mean_workers": cluster_rows.s_workers_active.mean(),
                        "mean_bases": cluster_rows.n_bases.mean(),
                        "mean_food_used": cluster_rows.s_food_used.mean(),
                        "mean_minerals_army": cluster_rows.s_minerals_army.mean(),
                        "mean_gas_army": cluster_rows.s_gas_army.mean(),
                    }
                )
    save_table(pd.DataFrame(matchup_clusters), "clusterability_matchup.csv")
    save_table(pd.DataFrame(matchup_profiles), "cluster_profiles_matchup.csv")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.lineplot(
        data=dim.query("period == 'recent'"),
        x="time_s",
        y="n80",
        hue="race",
        marker="o",
        ax=axes[0],
    )
    axes[0].set(title="Components needed for 80% variance", ylabel="PCA components")
    cluster_frame = pd.DataFrame(clusters).melt(
        id_vars=["race"],
        value_vars=["silhouette", "null_silhouette_mean"],
        var_name="series",
        value_name="score",
    )
    sns.barplot(data=cluster_frame, x="race", y="score", hue="series", ax=axes[1])
    axes[1].set(title="Static cluster separation vs unimodal null", ylabel="best silhouette")
    fig.tight_layout()
    fig.savefig(FIGURES / "structure_diagnostics.png", dpi=180)
    plt.close(fig)


def _future_rows(frame: pd.DataFrame, horizon: int = 120) -> pd.DataFrame:
    value_columns = [
        "army_value",
        "economy_value",
        "technology_value",
        "s_workers_active",
        "n_bases",
    ]
    future = frame[["game_id", "player_id", "time_s"] + value_columns].copy()
    future["time_s"] -= horizon
    future = future.rename(columns={column: f"future_{column}" for column in value_columns})
    merged = frame.merge(future, on=["game_id", "player_id", "time_s"], how="inner")
    for column in value_columns:
        merged[f"target_{column}"] = np.sign(
            merged[f"future_{column}"] - merged[column]
        ) * np.log1p(np.abs(merged[f"future_{column}"] - merged[column]))
    return merged


def _onehot_context(train: pd.DataFrame, test: pd.DataFrame, include_identity: bool = False):
    columns = ["opponent_race", "tournament"] + (["nickname"] if include_identity else [])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoded_train = encoder.fit_transform(train[columns])
    encoded_test = encoder.transform(test[columns])
    # Time is a strong, non-strategic explanation for investment growth. Include it in every
    # baseline so state representations only receive credit for information beyond game phase.
    time_train = train[["time_s"]].to_numpy(float) / 600
    time_test = test[["time_s"]].to_numpy(float) / 600
    return np.c_[encoded_train, time_train], np.c_[encoded_test, time_test]


def future_prediction(snapshots: pd.DataFrame) -> None:
    recent = add_investment_channels(
        snapshots.query("corpus == 'human_pro' and year >= 2023").copy()
    )
    rows = _future_rows(recent)
    target_columns = [
        "target_army_value",
        "target_economy_value",
        "target_technology_value",
        "target_s_workers_active",
        "target_n_bases",
    ]
    results = []
    early = []
    for race in RACES:
        race_rows = rows.query("race == @race and 180 <= time_s <= 600").reset_index(drop=True)
        columns = state_columns(race_rows, race)
        X_all = signed_log_matrix(race_rows, columns)
        y_all = race_rows[target_columns].to_numpy(float)
        groups = race_rows.game_id.to_numpy()
        splitter = GroupKFold(5)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X_all, groups=groups)):
            train, test = race_rows.iloc[train_idx], race_rows.iloc[test_idx]
            X_train, X_test = X_all[train_idx], X_all[test_idx]
            X_train, X_test, keep = nonconstant(X_train, X_test)
            scaler = StandardScaler().fit(X_train)
            Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)
            y_scaler = StandardScaler().fit(y_all[train_idx])
            y_train = y_scaler.transform(y_all[train_idx])
            y_test = y_scaler.transform(y_all[test_idx])
            context_train, context_test = _onehot_context(train, test)
            identity_train, identity_test = _onehot_context(train, test, include_identity=True)

            pca = PCA(n_components=0.90).fit(Z_train)
            cluster = KMeans(n_clusters=6, n_init=20, random_state=fold).fit(Z_train)
            cluster_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            regime_train = cluster_encoder.fit_transform(cluster.labels_[:, None])
            regime_test = cluster_encoder.transform(cluster.predict(Z_test)[:, None])

            # Two-step history; missing lags are imputed with the current state.
            lag = race_rows[["game_id", "player_id", "time_s"] + columns].copy()
            lag["time_s"] += 60
            lag = lag.rename(columns={column: f"lag_{column}" for column in columns})
            history = race_rows.merge(lag, on=["game_id", "player_id", "time_s"], how="left")
            X_history = signed_log_matrix(history, [f"lag_{column}" for column in columns])
            X_history = X_history[:, keep]
            hist_scaler = StandardScaler().fit(X_history[train_idx])
            H_train, H_test = (
                hist_scaler.transform(X_history[train_idx]),
                hist_scaler.transform(X_history[test_idx]),
            )

            designs = {
                "context": (context_train, context_test),
                "discrete_regime": (
                    np.c_[context_train, regime_train],
                    np.c_[context_test, regime_test],
                ),
                "continuous_pca90": (
                    np.c_[context_train, pca.transform(Z_train)],
                    np.c_[context_test, pca.transform(Z_test)],
                ),
                "continuous_full": (np.c_[context_train, Z_train], np.c_[context_test, Z_test]),
                "continuous_history": (
                    np.c_[context_train, Z_train, H_train - Z_train],
                    np.c_[context_test, Z_test, H_test - Z_test],
                ),
                "history_plus_identity": (
                    np.c_[identity_train, Z_train, H_train - Z_train],
                    np.c_[identity_test, Z_test, H_test - Z_test],
                ),
            }
            for model_name, (design_train, design_test) in designs.items():
                model = Ridge(alpha=10).fit(design_train, y_train)
                prediction = model.predict(design_test)
                results.append(
                    {
                        "race": race,
                        "fold": fold,
                        "model": model_name,
                        "r2": r2_score(y_test, prediction, multioutput="variance_weighted"),
                        "n_pca": pca.n_components_,
                    }
                )

        # Early-time oracle ceiling, using group CV and the full strategic state.
        for time_s in (180, 240, 300, 360, 420, 480):
            at_time = race_rows.loc[race_rows.time_s == time_s].reset_index(drop=True)
            X = signed_log_matrix(at_time, columns)
            y = at_time[target_columns].to_numpy(float)
            fold_scores = {"continuous_full": [], "plus_identity": []}
            for train_idx, test_idx in GroupKFold(5).split(X, groups=at_time.game_id):
                X_train, X_test, _ = nonconstant(X[train_idx], X[test_idx])
                scaler = StandardScaler().fit(X_train)
                X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
                y_scaler = StandardScaler().fit(y[train_idx])
                y_train, y_test = y_scaler.transform(y[train_idx]), y_scaler.transform(y[test_idx])
                context_train, context_test = _onehot_context(
                    at_time.iloc[train_idx], at_time.iloc[test_idx]
                )
                identity_train, identity_test = _onehot_context(
                    at_time.iloc[train_idx], at_time.iloc[test_idx], include_identity=True
                )
                for name, train_design, test_design in (
                    ("continuous_full", np.c_[context_train, X_train], np.c_[context_test, X_test]),
                    ("plus_identity", np.c_[identity_train, X_train], np.c_[identity_test, X_test]),
                ):
                    prediction = Ridge(alpha=10).fit(train_design, y_train).predict(test_design)
                    fold_scores[name].append(
                        r2_score(y_test, prediction, multioutput="variance_weighted")
                    )
            for name, scores in fold_scores.items():
                early.append({"race": race, "time_s": time_s, "model": name, "r2": np.mean(scores)})
    result_frame = pd.DataFrame(results)
    early_frame = pd.DataFrame(early)
    save_table(result_frame, "future_prediction.csv")
    save_table(early_frame, "early_predictability.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    order = [
        "context",
        "discrete_regime",
        "continuous_pca90",
        "continuous_full",
        "continuous_history",
        "history_plus_identity",
    ]
    sns.barplot(data=result_frame, x="model", y="r2", hue="race", order=order, ax=axes[0])
    axes[0].tick_params(axis="x", rotation=40)
    axes[0].set(
        title="Predicting allocation changes 120 s ahead", xlabel="", ylabel="cross-validated $R^2$"
    )
    sns.lineplot(
        data=early_frame, x="time_s", y="r2", hue="race", style="model", markers=True, ax=axes[1]
    )
    axes[1].set(
        title="When future policy becomes predictable",
        xlabel="observation cutoff (s)",
        ylabel="$R^2$",
    )
    fig.tight_layout()
    fig.savefig(FIGURES / "predictive_state.png", dpi=180)
    plt.close(fig)


def cross_period_prediction(snapshots: pd.DataFrame) -> None:
    human = add_investment_channels(snapshots.query("corpus == 'human_pro'").copy())
    rows = _future_rows(human).query("180 <= time_s <= 600").reset_index(drop=True)
    target_columns = [
        "target_army_value",
        "target_economy_value",
        "target_technology_value",
        "target_s_workers_active",
        "target_n_bases",
    ]
    output = []
    for race in RACES:
        group = rows.query("race == @race").copy().reset_index(drop=True)
        columns = state_columns(group, race)
        X = signed_log_matrix(group, columns)
        y = group[target_columns].to_numpy(float)
        period = np.where(group.year.eq(2019), "2019", "recent")
        for train_period, test_period in (("2019", "recent"), ("recent", "2019")):
            train_idx = np.flatnonzero(period == train_period)
            test_idx = np.flatnonzero(period == test_period)
            X_train, X_test, _ = nonconstant(X[train_idx], X[test_idx])
            scaler = StandardScaler().fit(X_train)
            Z_train, Z_test = scaler.transform(X_train), scaler.transform(X_test)
            y_scaler = StandardScaler().fit(y[train_idx])
            y_train, y_test = y_scaler.transform(y[train_idx]), y_scaler.transform(y[test_idx])
            context_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            context_train = context_encoder.fit_transform(group.iloc[train_idx][["opponent_race"]])
            context_test = context_encoder.transform(group.iloc[test_idx][["opponent_race"]])
            time_train = group.iloc[train_idx][["time_s"]].to_numpy() / 600
            time_test = group.iloc[test_idx][["time_s"]].to_numpy() / 600
            context_train = np.c_[context_train, time_train]
            context_test = np.c_[context_test, time_test]
            pca = PCA(n_components=0.90).fit(Z_train)
            cluster = KMeans(n_clusters=6, n_init=20, random_state=19).fit(Z_train)
            cluster_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            regime_train = cluster_encoder.fit_transform(cluster.labels_[:, None])
            regime_test = cluster_encoder.transform(cluster.predict(Z_test)[:, None])
            designs = {
                "context": (context_train, context_test),
                "discrete_regime": (
                    np.c_[context_train, regime_train],
                    np.c_[context_test, regime_test],
                ),
                "continuous_pca90": (
                    np.c_[context_train, pca.transform(Z_train)],
                    np.c_[context_test, pca.transform(Z_test)],
                ),
                "continuous_full": (np.c_[context_train, Z_train], np.c_[context_test, Z_test]),
            }
            for model_name, (design_train, design_test) in designs.items():
                prediction = Ridge(alpha=10).fit(design_train, y_train).predict(design_test)
                output.append(
                    {
                        "race": race,
                        "train_period": train_period,
                        "test_period": test_period,
                        "model": model_name,
                        "r2": r2_score(y_test, prediction, multioutput="variance_weighted"),
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                    }
                )
    save_table(pd.DataFrame(output), "cross_period_prediction.csv")


def milestone_cue_predictability(snapshots: pd.DataFrame, milestones: pd.DataFrame) -> None:
    recent = add_investment_channels(
        snapshots.query("corpus == 'human_pro' and year >= 2023").copy()
    )
    future = _future_rows(recent)
    target_columns = [
        "target_army_value",
        "target_economy_value",
        "target_technology_value",
        "target_s_workers_active",
        "target_n_bases",
    ]
    ignored = {"born:SCV", "born:Probe", "born:Drone", "born:MULE"}
    output = []
    events = milestones.query("corpus == 'human_pro'").copy()
    events["feature"] = events.kind + ":" + events.item
    events = events[~events.feature.isin(ignored)]
    for cutoff in (180, 240, 360):
        at_time = future.loc[future.time_s == cutoff].copy()
        prefix = events.loc[events.time_s <= cutoff].pivot_table(
            index=["game_id", "player_id"],
            columns="feature",
            values="time_s",
            aggfunc="count",
            fill_value=0,
        )
        prefix.columns = [f"cue_{column}" for column in prefix]
        group_all = at_time.merge(
            prefix.reset_index(), on=["game_id", "player_id"], how="left"
        ).fillna(0)
        for race in RACES:
            group = group_all.query("race == @race").reset_index(drop=True)
            cue_columns = [column for column in group if column.startswith("cue_")]
            full_columns = state_columns(group, race)
            cues = signed_log_matrix(group, cue_columns)
            full = signed_log_matrix(group, full_columns)
            y = group[target_columns].to_numpy(float)
            for fold, (train_idx, test_idx) in enumerate(
                GroupKFold(5).split(group, groups=group.game_id)
            ):
                y_scaler = StandardScaler().fit(y[train_idx])
                y_train, y_test = y_scaler.transform(y[train_idx]), y_scaler.transform(y[test_idx])
                context_train, context_test = _onehot_context(
                    group.iloc[train_idx], group.iloc[test_idx]
                )
                full_train, full_test, _ = nonconstant(full[train_idx], full[test_idx])
                full_scaler = StandardScaler().fit(full_train)
                designs = {
                    "context": (context_train, context_test),
                    "oracle_full_state": (
                        np.c_[context_train, full_scaler.transform(full_train)],
                        np.c_[context_test, full_scaler.transform(full_test)],
                    ),
                }
                variances = np.var(cues[train_idx], axis=0)
                order = np.argsort(variances)[::-1]
                for budget in (5, 10, 20, 50):
                    selected = order[: min(budget, np.count_nonzero(variances > 1e-10))]
                    cue_scaler = StandardScaler().fit(cues[train_idx][:, selected])
                    designs[f"milestone_top{budget}"] = (
                        np.c_[context_train, cue_scaler.transform(cues[train_idx][:, selected])],
                        np.c_[context_test, cue_scaler.transform(cues[test_idx][:, selected])],
                    )
                for name, (design_train, design_test) in designs.items():
                    prediction = Ridge(alpha=10).fit(design_train, y_train).predict(design_test)
                    output.append(
                        {
                            "time_s": cutoff,
                            "race": race,
                            "fold": fold,
                            "features": name,
                            "r2": r2_score(y_test, prediction, multioutput="variance_weighted"),
                            "n": len(group),
                        }
                    )
    save_table(pd.DataFrame(output), "milestone_cue_predictability.csv")


def policy_signatures(snapshots: pd.DataFrame, milestones: pd.DataFrame) -> None:
    recent = snapshots.query("corpus == 'human_pro' and year >= 2023 and time_s == 360").copy()
    opening = milestones.query("corpus == 'human_pro' and time_s <= 360 and time_s > 0").copy()
    opening["feature"] = opening.kind + ":" + opening.item
    pivot = opening.pivot_table(
        index=["game_id", "player_id"],
        columns="feature",
        values="time_s",
        aggfunc="count",
        fill_value=0,
    )
    pivot.columns = [f"m_{column}" for column in pivot.columns]
    pivot = pivot.reset_index()
    recent = recent.merge(pivot, on=["game_id", "player_id"], how="left").fillna(0)
    results = []
    for race in RACES:
        group = recent.query("race == @race").copy()
        counts = group.nickname.value_counts()
        selected = counts[counts >= 18].head(12).index
        group = group[group.nickname.isin(selected)].reset_index(drop=True)
        strategic = state_columns(group, race)
        mechanical = [column for column in MECHANICAL_FEATURES if column in group]
        milestone_columns = [column for column in group if column.startswith("m_")]
        # Retain opening features occurring in at least 2% of games to avoid a player lookup table.
        milestone_columns = [
            column for column in milestone_columns if (group[column] > 0).mean() >= 0.02
        ]
        context = pd.get_dummies(group[["opponent_race", "map_name"]], dtype=float).to_numpy()
        feature_sets = {
            "context": context,
            "strategic_state": np.c_[context, signed_log_matrix(group, strategic)],
            "opening_milestones": np.c_[context, signed_log_matrix(group, milestone_columns)],
            "mechanics": np.c_[context, signed_log_matrix(group, mechanical)],
            "strategy_plus_mechanics": np.c_[
                context,
                signed_log_matrix(group, strategic),
                signed_log_matrix(group, mechanical),
            ],
        }
        y = group.nickname.to_numpy()
        splitters = {
            "random": StratifiedKFold(5, shuffle=True, random_state=11).split(group, y),
            "tournament_holdout": LeaveOneGroupOut().split(group, y, groups=group.tournament),
        }
        cached_splits = {name: list(split) for name, split in splitters.items()}
        for validation, splits in cached_splits.items():
            for feature_name, X in feature_sets.items():
                scores = []
                f1s = []
                for train_idx, test_idx in splits:
                    if len(np.unique(y[train_idx])) < 2:
                        continue
                    model = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"),
                    ).fit(X[train_idx], y[train_idx])
                    prediction = model.predict(X[test_idx])
                    scores.append(accuracy_score(y[test_idx], prediction))
                    f1s.append(f1_score(y[test_idx], prediction, average="macro", zero_division=0))
                results.append(
                    {
                        "race": race,
                        "validation": validation,
                        "features": feature_name,
                        "n_players": len(selected),
                        "n_samples": len(group),
                        "chance": 1 / len(selected),
                        "accuracy": np.mean(scores),
                        "macro_f1": np.mean(f1s),
                    }
                )
    frame = pd.DataFrame(results)
    save_table(frame, "player_signatures.csv")


def bot_signature(snapshots: pd.DataFrame) -> None:
    results = []
    alpha = snapshots.query("corpus == 'alphastar_bnet'").copy()
    for cutoff in (180, 240, 360, 480):
        group = alpha.loc[alpha.time_s == cutoff].reset_index(drop=True)
        strategic_columns = state_columns(group, None)
        mechanics = [column for column in MECHANICAL_FEATURES if column in group]
        context = pd.get_dummies(
            group[["race", "opponent_race", "agent_stage"]], dtype=float
        ).to_numpy()
        designs = {
            "context": context,
            "strategic": np.c_[context, signed_log_matrix(group, strategic_columns)],
            "mechanical": np.c_[context, signed_log_matrix(group, mechanics)],
            "combined": np.c_[
                context,
                signed_log_matrix(group, strategic_columns),
                signed_log_matrix(group, mechanics),
            ],
        }
        y = group.is_bot.astype(int).to_numpy()
        for name, X in designs.items():
            fold_scores = []
            for train_idx, test_idx in GroupKFold(5).split(X, y, groups=group.game_id):
                X_train, X_test, _ = nonconstant(X[train_idx], X[test_idx])
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)
                ).fit(X_train, y[train_idx])
                fold_scores.append(roc_auc_score(y[test_idx], model.predict_proba(X_test)[:, 1]))
            results.append(
                {"time_s": cutoff, "features": name, "auc": np.mean(fold_scores), "n": len(group)}
            )
    frame = pd.DataFrame(results)
    save_table(frame, "bot_signature.csv")


def win_predictability(snapshots: pd.DataFrame) -> None:
    recent = snapshots.query("corpus == 'human_pro' and year >= 2023").copy()
    results = []
    all_columns = state_columns(recent, None)
    for cutoff in (180, 240, 300, 360, 480, 600):
        at_time = recent.loc[recent.time_s == cutoff].copy()
        rows = []
        for game_id, game in at_time.groupby("game_id"):
            if len(game) != 2:
                continue
            game = game.sort_values("player_id")
            first, second = game.iloc[0], game.iloc[1]
            x_first = signed_log_matrix(pd.DataFrame([first]), all_columns)[0]
            x_second = signed_log_matrix(pd.DataFrame([second]), all_columns)[0]
            rows.append(
                {
                    "game_id": game_id,
                    "won": int(first.won),
                    "race_1": first.race,
                    "race_2": second.race,
                    "map_name": first.map_name,
                    "difference": x_first - x_second,
                }
            )
        context_frame = pd.DataFrame(
            [{key: row[key] for key in ("race_1", "race_2", "map_name")} for row in rows]
        )
        context = pd.get_dummies(context_frame, dtype=float).to_numpy()
        difference = np.stack([row["difference"] for row in rows])
        y = np.array([row["won"] for row in rows])
        for name, X in {"context": context, "full_information": np.c_[context, difference]}.items():
            scores = []
            for train_idx, test_idx in StratifiedKFold(5, shuffle=True, random_state=9).split(X, y):
                X_train, X_test, _ = nonconstant(X[train_idx], X[test_idx])
                model = make_pipeline(
                    StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)
                ).fit(X_train, y[train_idx])
                scores.append(roc_auc_score(y[test_idx], model.predict_proba(X_test)[:, 1]))
            results.append(
                {"time_s": cutoff, "features": name, "auc": np.mean(scores), "n_games": len(rows)}
            )
    frame = pd.DataFrame(results)
    save_table(frame, "win_predictability.csv")


def allocation_motifs(snapshots: pd.DataFrame) -> None:
    human = add_investment_channels(snapshots.query("corpus == 'human_pro'").copy())
    rows = _future_rows(human)
    values = ["army_value", "economy_value", "technology_value"]
    output = []
    centers = []
    for period, years in (("2019", [2019]), ("recent", [2023, 2024])):
        for race in RACES:
            group = rows.loc[
                rows.year.isin(years) & (rows.race == race) & rows.time_s.between(180, 600)
            ]
            delta = np.stack(
                [
                    (group[f"future_{column}"] - group[column]).clip(lower=0).to_numpy(float)
                    for column in values
                ],
                axis=1,
            )
            total = delta.sum(axis=1)
            delta = delta[total > 0] / total[total > 0, None]
            output.append(
                {"period": period, "race": race, "representation": "allocation_share"}
                | cluster_diagnostics(delta)
            )
            model = KMeans(n_clusters=3, n_init=30, random_state=23).fit(delta)
            order = np.argsort(model.cluster_centers_[:, 0])[::-1]
            for motif, cluster_id in enumerate(order, start=1):
                center = model.cluster_centers_[cluster_id]
                centers.append(
                    {
                        "period": period,
                        "race": race,
                        "motif": motif,
                        "army_share": center[0],
                        "economy_share": center[1],
                        "technology_share": center[2],
                        "frequency": np.mean(model.labels_ == cluster_id),
                    }
                )
    frame = pd.DataFrame(output)
    save_table(frame, "allocation_motifs.csv")
    save_table(pd.DataFrame(centers), "allocation_motif_centers.csv")


def final_figures() -> None:
    """Render concise report figures from the saved evidence tables."""
    sns.set_theme(style="whitegrid", context="talk")
    dim = pd.read_csv(TABLES / "dimensionality.csv").query("period == 'recent'")
    clusters = pd.read_csv(TABLES / "clusterability.csv").query("period == 'recent'")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.lineplot(data=dim, x="time_s", y="n80", hue="race", marker="o", ax=axes[0])
    axes[0].set(
        title="Strategic state is not extremely low-dimensional",
        xlabel="game time (s)",
        ylabel="components for 80% variance",
        xticks=[240, 360, 480],
    )
    plot_clusters = clusters.melt(
        id_vars=["race"],
        value_vars=["silhouette", "null_silhouette_mean"],
        var_name="series",
        value_name="score",
    )
    plot_clusters["series"] = plot_clusters.series.map(
        {"silhouette": "SC2 states", "null_silhouette_mean": "matched Gaussian null"}
    )
    sns.barplot(data=plot_clusters, x="race", y="score", hue="series", ax=axes[1])
    axes[1].set(
        title="Weak race-level clustering at 6 minutes",
        xlabel="",
        ylabel="best silhouette",
        ylim=(0, 0.24),
    )
    axes[1].legend(title="")
    fig.tight_layout()
    fig.savefig(FIGURES / "structure_diagnostics.png", dpi=180)
    plt.close(fig)

    prediction = pd.read_csv(TABLES / "future_prediction.csv")
    early = pd.read_csv(TABLES / "early_predictability.csv")
    labels = {
        "context": "Context",
        "discrete_regime": "6 hard regimes",
        "continuous_pca90": "PCA (90%)",
        "continuous_full": "Full state",
        "continuous_history": "+ 60 s history",
        "history_plus_identity": "+ player ID",
    }
    prediction["label"] = prediction.model.map(labels)
    order = list(labels.values())
    early["label"] = early.model.map(
        {"continuous_full": "Current state", "plus_identity": "Current state + player ID"}
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.barplot(data=prediction, x="label", y="r2", hue="race", order=order, ax=axes[0])
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set(
        title="Continuous state predicts the next 120 seconds",
        xlabel="",
        ylabel="grouped-CV $R^2$",
    )
    sns.lineplot(
        data=early,
        x="time_s",
        y="r2",
        hue="race",
        style="label",
        markers=True,
        ax=axes[1],
    )
    axes[1].set(
        title="Predictability is highest in the opening",
        xlabel="observation cutoff (s)",
        ylabel="$R^2$ for next-120-s change",
    )
    axes[1].legend(title="")
    fig.tight_layout()
    fig.savefig(FIGURES / "predictive_state.png", dpi=180)
    plt.close(fig)

    cues = pd.read_csv(TABLES / "milestone_cue_predictability.csv")
    cues = cues.query("time_s == 180").groupby(["race", "features"], as_index=False).r2.mean()
    cue_labels = {
        "context": "Context",
        "milestone_top5": "5 cues",
        "milestone_top10": "10 cues",
        "milestone_top20": "20 cues",
        "milestone_top50": "50 cues",
        "oracle_full_state": "Full state",
    }
    cues = cues[cues.features.isin(cue_labels)].copy()
    cues["label"] = cues.features.map(cue_labels)
    player = pd.read_csv(TABLES / "player_signatures.csv").query(
        "validation == 'tournament_holdout'"
    )
    player_labels = {
        "context": "Context",
        "opening_milestones": "Opening",
        "strategic_state": "State",
        "mechanics": "Mechanics",
    }
    player = player[player.features.isin(player_labels)].copy()
    player["label"] = player.features.map(player_labels)
    bot = (
        pd.read_csv(TABLES / "bot_signature.csv")
        .query("features in ['context', 'strategic']")
        .copy()
    )
    bot["label"] = bot.features.map({"context": "Context", "strategic": "Strategic state"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    sns.barplot(
        data=cues,
        x="label",
        y="r2",
        hue="race",
        order=list(cue_labels.values()),
        ax=axes[0],
    )
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].set(title="Three-minute prefix predicts near future", xlabel="", ylabel="$R^2$")
    sns.barplot(data=player, x="label", y="accuracy", hue="race", ax=axes[1])
    axes[1].set(
        title="Top-player signatures: mostly mechanical",
        xlabel="",
        ylabel="held-out-tournament accuracy",
    )
    axes[1].tick_params(axis="x", rotation=30)
    sns.lineplot(data=bot, x="time_s", y="auc", hue="label", marker="o", ax=axes[2])
    axes[2].axhline(0.5, color="grey", linestyle="--", linewidth=1)
    axes[2].set(
        title="AlphaStar has an early strategic signature",
        xlabel="game time (s)",
        ylabel="paired-game AUC",
    )
    axes[2].legend(title="")
    fig.tight_layout()
    fig.savefig(FIGURES / "early_cues_and_signatures.png", dpi=180)
    plt.close(fig)


def main() -> None:
    print("loading compact tables")
    games = load_shards(ROOT, "games")
    players = load_shards(ROOT, "players")
    snapshots = load_shards(ROOT, "snapshots").fillna(0)
    milestones = load_shards(ROOT, "milestones")
    corpus_summary(games, players, snapshots)
    print("dimensionality and cluster tests")
    dimensionality_and_clusters(snapshots)
    print("future-policy prediction")
    future_prediction(snapshots)
    print("cross-period prediction")
    cross_period_prediction(snapshots)
    print("milestone cue budgets")
    milestone_cue_predictability(snapshots, milestones)
    print("player signatures")
    policy_signatures(snapshots, milestones)
    print("bot signatures")
    bot_signature(snapshots)
    print("win-state upper bound")
    win_predictability(snapshots)
    print("allocation motif tests")
    allocation_motifs(snapshots)
    final_figures()
    manifest = {
        "tables": sorted(path.name for path in TABLES.glob("*.csv")),
        "figures": sorted(path.name for path in FIGURES.glob("*.png")),
    }
    (ROOT / "outputs" / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
