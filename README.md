# SC2 strategic belief-state research

[![CI](https://github.com/jwm-dev/sc2-strategy-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/jwm-dev/sc2-strategy-structure/actions/workflows/ci.yml)

This repository studies strategic state in StarCraft II, from replay reconnaissance to a controlled
full-game belief-state benchmark in the retail simulator. The current result is an
information-sensitive TvZ opponent with a shared opening and three hidden unit commitments,
irreversible counter-doctrines, an explicit scouting action, a deterministic privileged expert, a
legal current-observation expert, and a recurrent legal-history controller.

On six paired held-out full-game contexts:

| controller | W-T-L | win rate | score rate |
|---|---:|---:|---:|
| current legal observation | 3-0-3 | 50.0% | 50.0% |
| recurrent belief | 6-0-0 | 100.0% | 100.0% |
| privileged oracle | 6-0-0 | 100.0% | 100.0% |
| recurrent belief, no scouting | 3-1-2 | 50.0% | 58.3% |

The belief closes 100% of the observed oracle score gap. The sample is deliberately small and the
clean outcome separation is concentrated in the mutalisk branch, so this is a mechanism
demonstration rather than a population performance claim. The evidence, limitations, rejected
benchmark variants, and concrete next experiment are in [REPORT.md](REPORT.md).

![Hidden-commitment benchmark](outputs/figures/hidden_commitment_benchmark.png)

## Live benchmark

Install the retail client and pinned bot dependencies using [docs/LIVE_SC2_SETUP.md](docs/LIVE_SC2_SETUP.md).
Then, from PowerShell:

```powershell
# One balanced 6-game controller entry, with at most two concurrent games.
.venv-bot\Scripts\python scripts\run_hidden_commitment_tournament.py `
  --controllers oracle --games-per-controller 6 --workers 2 --seed-start 42000 `
  --maps PortAleksanderLE `
  --branches roach_ravager mutalisk ling_flood `
  --phase-prefix hidden_v2_reproduction --max-game-seconds 1500

# Train the frozen 64-unit recurrent belief from short legal-history trajectories.
.venv-bot\Scripts\python scripts\train_hidden_commitment_belief.py `
  --input data\raw\hidden_commitment\hidden_v2_train_observation `
  --output outputs\models\hidden_commitment_belief_v2.pt `
  --hidden-size 64 --epochs 160 --seed 29 --device cuda

# Run the held-out controller with actual scouting.
.venv-bot\Scripts\python scripts\run_hidden_commitment_tournament.py `
  --controllers belief --artifact outputs\models\hidden_commitment_belief_v2.pt `
  --games-per-controller 6 --workers 2 --seed-start 42000 `
  --maps PortAleksanderLE `
  --branches roach_ravager mutalisk ling_flood `
  --phase-prefix hidden_v2_reproduction --max-game-seconds 1500 --device cuda
```

Raw trajectories include complete legal API observations, intervening legal history, own actions,
privileged training state, opponent state/actions where instrumentable, next states, rewards, and
outcome. They are intentionally ignored by Git. The frozen 159 KiB checkpoint, result tables, and
figure are committed.

## Replay and decision-state analyses

The earlier reproducible replay pipeline covers 3,649 professional trajectories and 360 AlphaStar
Battle.net replays. It tests temporal/switching representations, predictive commitments,
action-conditioned transitions, recursive updateability, and information-rate approximations. It
is retained as background evidence, not as an ontology of strategy.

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

Exact data sources and hashes are in [data/SOURCES.json](data/SOURCES.json). Downloads and derived
datasets stay under `data/` and are ignored by Git.

## Code map

- `src/sc2_strategy/hidden_commitment/`: information-sensitive opponent, doctrine executor,
  controllers, recurrent model, and fixed semantics.
- `src/sc2_strategy/belief/`: shared legal/privileged schemas and synchronized trajectory recorder.
- `scripts/run_hidden_commitment_game.py`: one full-game context.
- `scripts/run_hidden_commitment_tournament.py`: balanced paired runner with a hard two-worker cap.
- `scripts/train_hidden_commitment_belief.py`: privileged action-advantage distillation.
- `scripts/summarize_hidden_commitment.py`: win/score rates, paired bootstrap, gap recovery, figure.
- `src/sc2_strategy/{features,temporal,decision}.py`: prior replay analyses.
- `tests/`: feature, trajectory, and hidden-commitment no-leak regression tests.
