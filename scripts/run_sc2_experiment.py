"""Run one instrumented Zerg-versus-Terran controlled SC2 game.

Examples (from the repository root, using the bot environment)::

    .venv-bot/Scripts/python scripts/run_sc2_experiment.py --controller random --seed 1
    .venv-bot/Scripts/python scripts/run_sc2_experiment.py --controller model \
        --artifact outputs/models/belief.pt --seed 1
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHARPY = ROOT / "tools" / "vendor" / "sharpy-sc2"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SHARPY))
os.environ.setdefault("SC2PATH", r"C:\Program Files (x86)\StarCraft II")
# Sharpy resolves its config.ini relative to its repository directory.
os.chdir(SHARPY)

from dummies.zerg.macro_roach import MacroRoach
from dummies.zerg.mutalisk import MutaliskBot
from dummies.zerg.roach_hydra import RoachHydra
from sc2 import maps
from sc2.data import Race
from sc2.main import run_game
from sc2.player import Bot

from sc2_strategy.belief.controllers import (
    CyclicController,
    ModelController,
    RandomController,
)
from sc2_strategy.belief.features import legal_api_observation
from sc2_strategy.belief.runtime import (
    SharedStateHub,
    TrajectoryRecorder,
    build_research_bot_class,
    make_recording_opponent,
)

OPPONENTS = {
    "macro_roach": MacroRoach,
    "roach_hydra": RoachHydra,
    "mutalisk": MutaliskBot,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", choices=("random", "cyclic", "model"), default="random")
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--opponent", choices=tuple(OPPONENTS), default="macro_roach")
    parser.add_argument("--map", dest="map_name", default="PortAleksanderLE")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phase", default="integration")
    parser.add_argument("--max-game-seconds", type=int, default=900)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-replay", action="store_true")
    parser.add_argument("--disable-scouting", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.controller == "model" and args.artifact is None:
        raise SystemExit("--artifact is required with --controller model")

    game_id = (
        f"{args.phase}-{args.controller}-{args.opponent}-{args.map_name}-"
        f"s{args.seed:05d}"
    )
    hub = SharedStateHub(game_id)
    output_path = ROOT / "data" / "raw" / "bot_rollouts" / args.phase / f"{game_id}.json"
    replay_path = (
        ROOT / "outputs" / "logs" / "bot_replays" / f"{game_id}.SC2Replay"
        if args.save_replay
        else None
    )
    if replay_path is not None:
        replay_path.parent.mkdir(parents=True, exist_ok=True)

    if args.controller == "random":
        controller = RandomController(args.seed)
    elif args.controller == "cyclic":
        controller = CyclicController(args.seed % 6)
    else:
        controller = ModelController(
            (ROOT / args.artifact).resolve() if not args.artifact.is_absolute() else args.artifact,
            seed=args.seed,
            epsilon=args.epsilon,
            device=args.device,
        )

    recorder = TrajectoryRecorder(
        hub,
        output_path,
        {
            "phase": args.phase,
            "controller": args.controller,
            "artifact": str(args.artifact) if args.artifact else None,
            "opponent": args.opponent,
            "map": args.map_name,
            "seed": args.seed,
            "max_game_seconds": args.max_game_seconds,
            "fog_enabled": True,
            "scouting_enabled": not args.disable_scouting,
            "players_order": ["opponent", "research"],
        },
    )
    opponent = make_recording_opponent(OPPONENTS[args.opponent], hub)
    research_class = build_research_bot_class()
    research = research_class(
        controller,
        hub,
        recorder,
        scouting_enabled=not args.disable_scouting,
    )

    result = run_game(
        maps.get(args.map_name),
        # Opponent first: its exact self snapshot is published before the research
        # player's step, minimizing privileged-stream synchronization lag.
        [Bot(Race.Zerg, opponent), Bot(Race.Terran, research)],
        realtime=False,
        save_replay_as=str(replay_path) if replay_path else None,
        game_time_limit=args.max_game_seconds,
        random_seed=args.seed,
        disable_fog=False,
    )
    research_result = result[1] if isinstance(result, list) else result
    written = recorder.finalize(
        research_result,
        terminal_legal_api=legal_api_observation(research),
    )
    print(
        f"game_complete id={game_id} result={research_result} "
        f"decisions={len(recorder.rows)} output={written}",
        flush=True,
    )


if __name__ == "__main__":
    main()
