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

## Run the information-sensitive benchmark

The current benchmark uses a 1,500-second cap so games normally resolve. Its hidden opponent shares
all tech structures and randomly commits only its unit production. `--branch auto` is the default;
the tournament runner accepts a balanced concealed branch cycle for paired evaluation.

Run one game:

```powershell
.venv-bot\Scripts\python scripts\run_hidden_commitment_game.py `
  --controller oracle --branch auto --map PortAleksanderLE `
  --seed 42000 --phase hidden_example --max-game-seconds 1500 --save-replay
```

Run the reproducible six-context privileged and current-observation gate (the runner refuses more
than two concurrent games):

```powershell
.venv-bot\Scripts\python scripts\run_hidden_commitment_tournament.py `
  --controllers oracle --games-per-controller 6 --workers 2 --seed-start 42000 `
  --maps PortAleksanderLE `
  --branches roach_ravager mutalisk ling_flood `
  --phase-prefix hidden_v2_gate --max-game-seconds 1500
.venv-bot\Scripts\python scripts\run_hidden_commitment_tournament.py `
  --controllers observation --games-per-controller 6 --workers 2 --seed-start 42000 `
  --maps PortAleksanderLE `
  --branches roach_ravager mutalisk ling_flood `
  --phase-prefix hidden_v2_gate --max-game-seconds 1500
```

Collect 18 short two-decision training games, train one recurrent controller, and run it with and
without its legal scanner-sweep action:

```powershell
.venv-bot\Scripts\python scripts\run_hidden_commitment_tournament.py `
  --controllers observation --games-per-controller 18 --workers 2 --seed-start 43000 `
  --maps PortAleksanderLE `
  --branches roach_ravager mutalisk ling_flood `
  --phase-prefix hidden_v2_train --max-game-seconds 540
.venv-bot\Scripts\python scripts\train_hidden_commitment_belief.py `
  --input data\raw\hidden_commitment\hidden_v2_train_observation `
  --output outputs\models\hidden_commitment_belief_v2.pt `
  --hidden-size 64 --epochs 160 --seed 29 --device cuda
.venv-bot\Scripts\python scripts\run_hidden_commitment_tournament.py `
  --controllers belief --artifact outputs\models\hidden_commitment_belief_v2.pt `
  --games-per-controller 6 --workers 2 --seed-start 42000 `
  --maps PortAleksanderLE `
  --branches roach_ravager mutalisk ling_flood `
  --phase-prefix hidden_v2_heldout --max-game-seconds 1500 --device cuda
.venv-bot\Scripts\python scripts\run_hidden_commitment_tournament.py `
  --controllers belief --artifact outputs\models\hidden_commitment_belief_v2.pt `
  --belief-max-scouts 0 --games-per-controller 6 --workers 2 --seed-start 42000 `
  --maps PortAleksanderLE `
  --branches roach_ravager mutalisk ling_flood `
  --phase-prefix hidden_v2_no_scout --max-game-seconds 1500 --device cuda
```

Summarize the four paired entries with the analysis environment:

```powershell
.venv\Scripts\python scripts\summarize_hidden_commitment.py `
  --controllers `
    observation=data\raw\hidden_commitment\hidden_v2_gate_observation `
    belief=data\raw\hidden_commitment\hidden_v2_heldout_belief `
    oracle=data\raw\hidden_commitment\hidden_v2_gate_oracle `
    belief_no_scout=data\raw\hidden_commitment\hidden_v2_no_scout_belief `
  --output-dir outputs\tables\hidden_commitment `
  --figure outputs\figures\hidden_commitment_benchmark.png `
  --bootstrap 20000 --seed 43
```

The six-game result in the report is intentionally treated as a mechanism gate; the documented
next experiment is a larger multi-map replication.

## Legacy generic benchmark

The generic macro-intent system remains available for comparison, but its actions did not establish
an exploitable privileged-information gap and it is no longer the primary benchmark.

### Run a legacy game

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
