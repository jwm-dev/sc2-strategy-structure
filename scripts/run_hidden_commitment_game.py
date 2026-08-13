"""Run one full-game hidden-commitment TvZ benchmark context."""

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
os.chdir(SHARPY)

from sc2 import maps
from sc2.data import Race
from sc2.main import run_game
from sc2.player import Bot

from sc2_strategy.belief.features import legal_api_observation
from sc2_strategy.belief.runtime import SharedStateHub, TrajectoryRecorder
from sc2_strategy.hidden_commitment.controllers import (
    BeliefAdvantageController,
    DeterministicExpertController,
    FixedCounterController,
)
from sc2_strategy.hidden_commitment.runtime import (
    build_counter_bot_class,
    build_hidden_opponent,
)
from sc2_strategy.hidden_commitment.schema import (
    BRANCHES,
    DEFAULT_MAX_GAME_SECONDS,
    CommitmentBranch,
    CounterAction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controller",
        choices=("oracle", "observation", "belief", "anti_armor", "anti_air", "anti_swarm"),
        required=True,
    )
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--branch", choices=("auto", *BRANCHES), default="auto")
    parser.add_argument("--map", dest="map_name", default="PortAleksanderLE")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phase", default="pilot")
    parser.add_argument("--max-game-seconds", type=int, default=DEFAULT_MAX_GAME_SECONDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--belief-max-scouts", type=int, default=1)
    parser.add_argument("--save-replay", action="store_true")
    return parser.parse_args()


def resolve_branch(name: str, seed: int) -> CommitmentBranch:
    if name != "auto":
        return CommitmentBranch[name.upper()]
    return CommitmentBranch(int(np.random.default_rng(seed).integers(len(CommitmentBranch))))


def make_controller(args: argparse.Namespace):
    if args.controller == "oracle":
        return DeterministicExpertController("privileged")
    if args.controller == "observation":
        return DeterministicExpertController("observation")
    if args.controller == "belief":
        if args.artifact is None:
            raise SystemExit("--artifact is required with --controller belief")
        artifact = args.artifact if args.artifact.is_absolute() else ROOT / args.artifact
        return BeliefAdvantageController(
            artifact,
            device=args.device,
            max_scouts=args.belief_max_scouts,
        )
    action = CounterAction[args.controller.upper()]
    return FixedCounterController(action)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    branch = resolve_branch(args.branch, args.seed)
    game_id = (
        f"{args.phase}-{args.controller}-{branch.name.lower()}-{args.map_name}-s{args.seed:05d}"
    )
    hub = SharedStateHub(game_id)
    output_path = ROOT / "data" / "raw" / "hidden_commitment" / args.phase / f"{game_id}.json"
    replay_path = (
        ROOT / "outputs" / "logs" / "hidden_commitment_replays" / f"{game_id}.SC2Replay"
        if args.save_replay
        else None
    )
    if replay_path is not None:
        replay_path.parent.mkdir(parents=True, exist_ok=True)
    recorder = TrajectoryRecorder(
        hub,
        output_path,
        {
            "benchmark": "hidden_commitment_v2",
            "phase": args.phase,
            "controller": args.controller,
            "artifact": str(args.artifact) if args.artifact else None,
            "opponent": "shared_opening_hidden_commitment",
            "branch": branch.name.lower(),
            "map": args.map_name,
            "seed": args.seed,
            "max_game_seconds": args.max_game_seconds,
            "fog_enabled": True,
            "players_order": ["opponent", "research"],
        },
    )
    opponent = build_hidden_opponent(branch, hub)
    research = build_counter_bot_class()(make_controller(args), hub, recorder)
    result = run_game(
        maps.get(args.map_name),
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
        f"game_complete id={game_id} branch={branch.name.lower()} "
        f"result={research_result} decisions={len(recorder.rows)} output={written}",
        flush=True,
    )


if __name__ == "__main__":
    main()
