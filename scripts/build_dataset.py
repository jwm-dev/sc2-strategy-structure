"""Build compact Parquet trajectory tables from the extracted replay corpora."""

from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from sc2_strategy.features import process_path

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"


def write_table(rows: list[dict], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame.from_records(rows)
    frame.to_parquet(destination, index=False, compression="zstd")


def process_group(name: str, paths: list[Path], workers: int, step: int, max_seconds: int) -> None:
    destinations = {
        table: PROCESSED / "shards" / table / f"{name}.parquet"
        for table in ("games", "players", "snapshots", "milestones")
    }
    if all(path.exists() for path in destinations.values()):
        print(f"already built {name}")
        return
    tables: list[list[dict]] = [[], [], [], []]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        arguments = ((str(path), step, max_seconds) for path in paths)
        for index, result in enumerate(executor.map(_run, arguments, chunksize=1), start=1):
            for output, rows in zip(tables, result):
                output.extend(rows)
            if index % 50 == 0 or index == len(paths):
                print(f"  {name}: {index}/{len(paths)}")
    for (table, destination), rows in zip(destinations.items(), tables):
        write_table(rows, destination)
        print(f"  wrote {table}: {len(rows):,}")


def _run(arguments):
    return process_path(*arguments)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--step-seconds", type=int, default=30)
    parser.add_argument("--max-seconds", type=int, default=1200)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    shards = PROCESSED / "shards"
    if args.rebuild and shards.exists():
        shutil.rmtree(shards)

    groups = []
    sc2_root = INTERIM / "sc2egset"
    for pack in sorted(sc2_root.iterdir() if sc2_root.exists() else []):
        paths = sorted((pack / "games").glob("*.json"))
        if paths:
            groups.append((pack.name, paths))
    alpha_paths = sorted((INTERIM / "alphastar" / "replays").rglob("*.SC2Replay"))
    if alpha_paths:
        groups.append(("2019_AlphaStar_BattleNet", alpha_paths))

    for name, paths in groups:
        process_group(name, paths, args.workers, args.step_seconds, args.max_seconds)


if __name__ == "__main__":
    main()
