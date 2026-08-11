"""Idempotently unpack the selected SC2EGSet and AlphaStar archives."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if destination not in target.parents and target != destination:
            raise ValueError(f"unsafe archive path: {member.filename}")
    archive.extractall(destination)


def extract_sc2egset(outer_path: Path) -> None:
    stem = outer_path.stem
    destination = INTERIM / "sc2egset" / stem
    games = destination / "games"
    marker = games / ".complete"
    if marker.exists():
        print(f"already extracted {stem}")
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(outer_path) as outer:
        safe_extract(outer, destination)
    nested = destination / f"{stem}_data.zip"
    games.mkdir(exist_ok=True)
    with zipfile.ZipFile(nested) as archive:
        safe_extract(archive, games)
    marker.touch()
    print(f"extracted {stem}: {len(list(games.glob('*.json')))} games")


def extract_alphastar(path: Path) -> None:
    destination = INTERIM / "alphastar"
    replay_marker = destination / "replays" / ".complete"
    if replay_marker.exists():
        print("already extracted AlphaStar")
        return
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        safe_extract(archive, destination / "supplement")
    replays_zip = destination / "supplement" / "Supplementary Information" / "replays.zip"
    replay_marker.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(replays_zip) as archive:
        safe_extract(archive, replay_marker.parent)
    replay_marker.touch()
    print(f"extracted AlphaStar: {len(list(replay_marker.parent.rglob('*.SC2Replay')))} replays")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-smoke", action="store_true", help="Also unpack any small smoke-test archive"
    )
    args = parser.parse_args()
    INTERIM.mkdir(parents=True, exist_ok=True)
    for path in sorted(RAW.glob("*.zip")):
        if path.name == "alphastar_supplementary.zip":
            extract_alphastar(path)
        elif path.name.startswith(("2019_", "2023_", "2024_")) or args.include_smoke:
            extract_sc2egset(path)


if __name__ == "__main__":
    main()
