# SC2 strategic-structure investigation

[![CI](https://github.com/jwm-dev/sc2-strategy-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/jwm-dev/sc2-strategy-structure/actions/workflows/ci.yml)

This repository is a reproducible empirical investigation of strategy and policy in real
StarCraft II play. It uses 3,649 professional human trajectories from SC2EGSet and 360 raw
AlphaStar Battle.net replays. The conclusions and concrete thesis/bot recommendation are in
[REPORT.md](REPORT.md).

The current result is deliberately negative: the earlier 8D commitment forecast embedding is not a
decision state. A 64D continuous decision signature nearly preserves the regularized full-history
observational reference, but is not recursively closed; small discrete and hybrid codes have much
higher decision distortion. The next decisive experiment is randomized macro control followed by a
paired bot-strength A/B test.

## Reproduce

PowerShell, from the repository root:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]
.venv\Scripts\python scripts\download_data.py
.venv\Scripts\python scripts\extract_data.py
.venv\Scripts\python scripts\build_dataset.py --workers 8
.venv\Scripts\python scripts\run_analysis.py
.venv\Scripts\python scripts\run_temporal_analysis.py
.venv\Scripts\python scripts\run_decision_state_analysis.py
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check .
```

The extraction expands to roughly 34 GiB. Downloads, extraction, and shard construction are
idempotent. The original static analysis takes about four minutes after the compact Parquet shards
exist. The temporal representation sweep is longer and writes restart-safe checkpoints after every
race/fold. It uses eight numerical threads by default; set `SC2_ANALYSIS_THREADS` to override that
limit. The decision-state extension likewise checkpoints each race/fold and tests action-conditioned
joint transitions, observational action-value fidelity, recursive updates, and finite-rate codes.
StarCraft II itself is not required: SC2EGSet supplies normalized tracker events and the raw
AlphaStar files are decoded with Blizzard's `s2protocol` package.

Exact source URLs and SHA-256 digests are in [data/SOURCES.json](data/SOURCES.json). Large raw,
intermediate, and processed files are intentionally ignored by git. Final evidence is retained
as CSV in `outputs/tables/` and as report figures in `outputs/figures/`.

## Pipeline

- `src/sc2_strategy/replay.py`: normalized SC2EGSet and raw `SC2Replay` loaders.
- `src/sc2_strategy/features.py`: replay events to 30-second player snapshots and milestones.
- `src/sc2_strategy/analysis.py`: shared representations, PCA, cluster/null diagnostics.
- `src/sc2_strategy/temporal.py`: direct commitment targets, causal histories and HMM filtering.
- `src/sc2_strategy/decision.py`: joint-player histories, macro actions, consequences, and
  information-rate utilities.
- `scripts/run_analysis.py`: grouped validation, cross-era tests, signatures, and figures.
- `scripts/run_temporal_analysis.py`: matched-complexity temporal/switching sweeps, predictive
  bottlenecks, change points, artifact controls, transfer tests, and temporal figures.
- `scripts/run_decision_state_analysis.py`: Markov and observational decision-sufficiency tests,
  overlap diagnostics, recursive state updates, and rate-distortion frontiers.
- `tests/`: canonicalization and trajectory-state regression tests.

All within-era strategic forecasts use game-grouped folds. Replay action comparisons are explicitly
observational and restricted to propensity-overlap regions; they are not causal counterfactual
claims. This repository establishes a full-replay structural result, not a fog-of-war state.
