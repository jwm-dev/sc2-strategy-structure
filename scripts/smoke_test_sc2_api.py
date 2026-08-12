"""Launch a short local SC2 game to verify the retail client and raw API."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Difficulty, Race
from sc2.main import run_game
from sc2.player import Bot, Computer


class SmokeBot(BotAI):
    async def on_start(self) -> None:
        print(
            f"api_ready map={self.game_info.map_name!r} "
            f"start={self.start_location} enemy_starts={self.enemy_start_locations}",
            flush=True,
        )

    async def on_step(self, iteration: int) -> None:
        if iteration == 0:
            print(
                f"observation game_loop={self.state.game_loop} workers={self.workers.amount} "
                f"townhalls={self.townhalls.amount} minerals={self.minerals}",
                flush=True,
            )
        if self.time >= 12:
            await self.client.leave()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default="Equilibrium513AIE")
    parser.add_argument(
        "--sc2-path", default=r"C:\Program Files (x86)\StarCraft II"
    )
    args = parser.parse_args()
    sc2_path = Path(args.sc2_path)
    if not sc2_path.exists():
        raise FileNotFoundError(sc2_path)
    os.environ["SC2PATH"] = str(sc2_path)
    result = run_game(
        maps.get(args.map),
        [Bot(Race.Terran, SmokeBot()), Computer(Race.Zerg, Difficulty.VeryEasy)],
        realtime=False,
        disable_fog=False,
    )
    print(f"result={result}", flush=True)


if __name__ == "__main__":
    main()
