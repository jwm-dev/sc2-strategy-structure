"""Reproducibly download the public replay/trajectory archives used in this study."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "SOURCES.json"
RAW = ROOT / "data" / "raw"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_sha: str) -> None:
    if destination.exists() and sha256(destination) == expected_sha:
        print(f"verified {destination.name}")
        return
    partial = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "sc2-strategy-research/0.1"})
    print(f"downloading {destination.name}")
    with urllib.request.urlopen(request) as response, partial.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        copied = 0
        while block := response.read(1024 * 1024):
            output.write(block)
            copied += len(block)
            if total:
                print(f"  {copied / total:6.1%}", end="\r", flush=True)
    print(" " * 20, end="\r")
    actual = sha256(partial)
    if actual != expected_sha:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {destination.name}: {actual}")
    partial.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--period",
        choices=("all", "2019", "recent", "alphastar"),
        default="all",
        help="Subset to fetch; 'all' is the analysis corpus.",
    )
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["sources"]
    RAW.mkdir(parents=True, exist_ok=True)

    if args.period in {"all", "2019", "recent"}:
        source = manifest["sc2egset"]
        for filename, expected in source["files"].items():
            if args.period != "all" and not filename.startswith(
                args.period if args.period == "2019" else ("2023", "2024")
            ):
                continue
            download(source["url_template"].format(filename=filename), RAW / filename, expected)
    if args.period in {"all", "alphastar"}:
        source = manifest["alphastar"]
        download(source["url"], RAW / source["filename"], source["sha256"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
