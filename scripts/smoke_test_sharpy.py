"""Run Sharpy's established Terran scripted architecture against local AI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHARPY = ROOT / "tools" / "vendor" / "sharpy-sc2"
sys.path.insert(0, str(SHARPY))
os.chdir(SHARPY)
os.environ.setdefault("SC2PATH", r"C:\Program Files (x86)\StarCraft II")

from dummies.terran.terran_silver_bio import TerranSilverBio
from sc2 import maps
from sc2.data import Difficulty, Race
from sc2.main import run_game
from sc2.player import Bot, Computer


class TimedTerranSilverBio(TerranSilverBio):
    async def on_step(self, iteration: int) -> None:
        await super().on_step(iteration)
        if self.time >= 90:
            print(
                f"sharpy_ready workers={self.workers.amount} army={self.supply_army} "
                f"bases={self.townhalls.amount} minerals={self.minerals}",
                flush=True,
            )
            await self.client.leave()


if __name__ == "__main__":
    result = run_game(
        maps.get("PortAleksanderLE"),
        [
            Bot(Race.Terran, TimedTerranSilverBio()),
            Computer(Race.Zerg, Difficulty.VeryEasy),
        ],
        realtime=False,
        disable_fog=False,
    )
    print(f"result={result}", flush=True)
