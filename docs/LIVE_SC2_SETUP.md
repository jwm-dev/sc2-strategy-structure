# Live SC2 belief-control runtime

The live experiment uses the retail Windows StarCraft II client, BurnySC2's raw API client, and
Sharpy's scripted build, placement, worker, micro, and combat plumbing. StarCraft II itself cannot
be redistributed by this repository.

## Install

1. Install the official Battle.net desktop application and use it to install StarCraft II. The
   tested client is `5.0.16.97563` at `C:\Program Files (x86)\StarCraft II`.
2. Read Blizzard's AI/ML license linked from
   [s2client-proto](https://github.com/Blizzard/s2client-proto#downloads).
3. Install 64-bit Python 3.11 and Git, then run from an ordinary PowerShell prompt:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_sc2_runtime.ps1 -AcceptBlizzardAILicense
```

The setup script keeps Python, source checkouts, and downloaded archives inside this repository.
The only non-repository write is installation of the official map pack into StarCraft II's `Maps`
directory. All external revisions and the map SHA-256 are pinned in
[`data/SC2_RUNTIME_SOURCES.json`](../data/SC2_RUNTIME_SOURCES.json).

## Run a game

```powershell
.venv-bot\Scripts\python scripts\run_sc2_experiment.py `
  --controller random --opponent macro_roach --map PortAleksanderLE `
  --seed 1000 --phase example --max-game-seconds 720 --save-replay
```

Run a bounded batch (the runner deliberately refuses more than two concurrent games):

```powershell
.venv-bot\Scripts\python scripts\run_sc2_batch.py `
  --games 48 --workers 2 --controller random `
  --opponents macro_roach roach_hydra mutalisk `
  --maps PortAleksanderLE KairosJunctionLE `
  --seed-start 1000 --phase rollout_train --max-game-seconds 720
```

Raw game JSON is written under `data/raw/bot_rollouts/`; per-game logs and optional replays are
under `outputs/logs/`. These large artifacts are ignored by Git. Every transition contains the
legal Terran observation, previous macro action, exact own and opponent state streams, API actions
from both players, next observation/state, opponent commitments, dense reward, and outcome.

## Train and evaluate

```powershell
.venv-bot\Scripts\python scripts\train_sc2_controllers.py `
  --data-dir data\raw\bot_rollouts\rollout_train `
  --output-dir outputs\models\live --latent-dim 128 --epochs 300
```

Pass one of the emitted artifacts to `run_sc2_batch.py` with `--controller model --artifact ...`.
Use a distinct phase directory for observation, belief, and oracle runs while holding seeds,
opponents, maps, and time limits fixed. `scripts/summarize_sc2_tournament.py` computes strict win
rate, score rate, paired bootstrap intervals, and the recovered oracle gap.

The reported primary tournament was produced with:

```powershell
.venv-bot\Scripts\python scripts\run_sc2_tournament.py `
  --entries observation=outputs\models\live\observation-z128.pt `
            belief=outputs\models\live\belief-z128.pt `
            oracle=outputs\models\live\oracle-z128.pt `
  --games-per-entry 18 --workers 2 --seed-start 5000 `
  --phase-prefix tournament_main --max-game-seconds 720 --device cpu
.venv-bot\Scripts\python scripts\summarize_sc2_tournament.py `
  --controllers observation=data\raw\bot_rollouts\tournament_main_observation `
                belief=data\raw\bot_rollouts\tournament_main_belief `
                oracle=data\raw\bot_rollouts\tournament_main_oracle `
  --output-dir outputs\tables\live_belief --bootstrap 20000
```

Each seed is paired within one opponent-map context. The runner interleaves controllers and refuses
more than two simultaneous games. Existing valid game files are resumed rather than overwritten,
and a failed launch is retried up to three times.

For a paired information-value control, the tournament runner can disable scan execution for only
one otherwise identical entry:

```powershell
.venv-bot\Scripts\python scripts\run_sc2_tournament.py `
  --entries scout_on=outputs\models\live\belief-z128.pt `
            scout_off=outputs\models\live\belief-z128.pt `
  --disable-scouting-for scout_off --games-per-entry 12 --workers 2 `
  --phase-prefix tournament_scout --seed-start 8000
```
