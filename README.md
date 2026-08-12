# SC2 strategic-structure investigation

[![CI](https://github.com/jwm-dev/sc2-strategy-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/jwm-dev/sc2-strategy-structure/actions/workflows/ci.yml)

This repository now contains two linked studies of strategic state in StarCraft II:

1. the earlier replay analysis of 3,649 professional trajectories and 360 AlphaStar Battle.net
   replays; and
2. a live, controlled TvZ system that runs the retail SC2 simulator, randomizes a fixed six-action
   macro interface, learns a recurrent belief from legal observations plus own actions, and compares
   observation, belief, and privileged-oracle controllers in paired games.

The live controller is built on Sharpy so placement, build execution, workers, micro, defense, and
combat are held fixed. At each 30-second strategic decision it records the complete legal raw API
observation, both player clients' exact own-state streams, both action streams, next states, rewards,
and outcome. The conclusions and concrete thesis/bot recommendation are in [REPORT.md](REPORT.md).

The main result is deliberately negative. The recurrent belief improves held-out hidden-state and
future-state prediction by 18.8% and 25.3%, but in 18 paired live contexts it exactly ties the
current-observation controller at a 0.556 score rate. The privileged oracle reaches 0.667, although
the paired oracle gap is not established at this sample size. The project therefore recommends
decision-aware belief learning from privileged action advantages and controlled latent transitions,
not more reconstruction or a hand-built strategy ontology.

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

For the live SC2 experiment, first follow [docs/LIVE_SC2_SETUP.md](docs/LIVE_SC2_SETUP.md). The
short path after installation is:

```powershell
.venv-bot\Scripts\python scripts\run_sc2_batch.py `
  --games 48 --workers 2 --controller random --phase rollout_train `
  --opponents macro_roach roach_hydra mutalisk `
  --maps PortAleksanderLE KairosJunctionLE --seed-start 1000 `
  --max-game-seconds 720
.venv-bot\Scripts\python scripts\train_sc2_controllers.py `
  --data-dir data\raw\bot_rollouts\rollout_train `
  --output-dir outputs\models\live --latent-dim 128 --epochs 300
```

The extraction expands to roughly 34 GiB. Downloads, extraction, and shard construction are
idempotent. The original static analysis takes about four minutes after the compact Parquet shards
exist. The temporal representation sweep is longer and writes restart-safe checkpoints after every
race/fold. It uses eight numerical threads by default; set `SC2_ANALYSIS_THREADS` to override that
limit. The decision-state extension likewise checkpoints each race/fold and tests action-conditioned
joint transitions, observational action-value fidelity, recursive updates, and finite-rate codes.
StarCraft II is not required for the replay pipeline. The live controller pipeline does require a
retail SC2 installation and official maps; those assets cannot be redistributed here.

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
- `src/sc2_strategy/belief/`: live legal/privileged feature schemas, synchronized instrumentation,
  matched controller models, datasets, and offline fitted-Q training.
- `scripts/run_analysis.py`: grouped validation, cross-era tests, signatures, and figures.
- `scripts/run_temporal_analysis.py`: matched-complexity temporal/switching sweeps, predictive
  bottlenecks, change points, artifact controls, transfer tests, and temporal figures.
- `scripts/run_decision_state_analysis.py`: Markov and observational decision-sufficiency tests,
  overlap diagnostics, recursive state updates, and rate-distortion frontiers.
- `scripts/run_sc2_experiment.py`: one instrumented live TvZ game.
- `scripts/run_sc2_batch.py` and `scripts/run_sc2_tournament.py`: bounded-concurrency randomized
  rollout collection and paired controller evaluation.
- `scripts/train_sc2_controllers.py`: matched observation, GRU belief, and oracle training.
- `tests/`: canonicalization and trajectory-state regression tests.

All within-era strategic forecasts use game-grouped folds. Replay action comparisons are explicitly
observational and restricted to propensity-overlap regions; they are not causal counterfactual
claims. This repository establishes a full-replay structural result, not a fog-of-war state.
