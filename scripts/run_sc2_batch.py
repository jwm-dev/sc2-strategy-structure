"""Launch a reproducible batch of live SC2 games with bounded concurrency."""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_sc2_experiment.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--controller", choices=("random", "cyclic", "model"), default="random")
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--opponents", nargs="+", default=["macro_roach", "roach_hydra", "mutalisk"])
    parser.add_argument("--maps", nargs="+", default=["PortAleksanderLE", "KairosJunctionLE"])
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--max-game-seconds", type=int, default=900)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--disable-scouting", action="store_true")
    return parser.parse_args()


def output_path(args: argparse.Namespace, seed: int, opponent: str, map_name: str) -> Path:
    game_id = f"{args.phase}-{args.controller}-{opponent}-{map_name}-s{seed:05d}"
    return ROOT / "data" / "raw" / "bot_rollouts" / args.phase / f"{game_id}.json"


def run_one(args: argparse.Namespace, job: tuple[int, str, str]) -> dict:
    seed, opponent, map_name = job
    destination = output_path(args, seed, opponent, map_name)
    if destination.exists() and not args.overwrite:
        try:
            payload = json.loads(destination.read_text(encoding="utf-8"))
            return {
                "seed": seed,
                "opponent": opponent,
                "map": map_name,
                "status": "skipped",
                "result": payload["metadata"]["result"],
                "decisions": len(payload["transitions"]),
            }
        except (json.JSONDecodeError, KeyError):
            pass

    log_path = ROOT / "outputs" / "logs" / "bot_games" / args.phase / f"{destination.stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(RUNNER),
        "--controller",
        args.controller,
        "--opponent",
        opponent,
        "--map",
        map_name,
        "--seed",
        str(seed),
        "--phase",
        args.phase,
        "--max-game-seconds",
        str(args.max_game_seconds),
        "--epsilon",
        str(args.epsilon),
        "--device",
        args.device,
    ]
    if args.artifact:
        command.extend(["--artifact", str(args.artifact)])
    if args.disable_scouting:
        command.append("--disable-scouting")
    started = time.perf_counter()
    completed = None
    attempts = 0
    while attempts < 3:
        attempts += 1
        with log_path.open("a" if attempts > 1 else "w", encoding="utf-8") as log:
            if attempts > 1:
                log.write(f"\n===== retry {attempts} =====\n")
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(300, args.max_game_seconds * 2),
                check=False,
            )
        if completed.returncode == 0 and destination.exists():
            break
        time.sleep(2 * attempts)
    assert completed is not None
    elapsed = time.perf_counter() - started
    record = {
        "seed": seed,
        "opponent": opponent,
        "map": map_name,
        "status": "complete" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode,
        "attempts": attempts,
        "wall_seconds": round(elapsed, 2),
        "log": str(log_path),
    }
    if destination.exists():
        payload = json.loads(destination.read_text(encoding="utf-8"))
        record["result"] = payload["metadata"]["result"]
        record["decisions"] = len(payload["transitions"])
    return record


def main() -> None:
    args = parse_args()
    if not 1 <= args.workers <= 2:
        raise SystemExit("--workers must be 1 or 2; two games already launch four SC2 clients")
    combinations = list(itertools.product(args.opponents, args.maps))
    jobs = [
        (
            args.seed_start + index,
            combinations[index % len(combinations)][0],
            combinations[index % len(combinations)][1],
        )
        for index in range(args.games)
    ]
    manifest_path = ROOT / "outputs" / "logs" / "bot_games" / args.phase / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"batch_start phase={args.phase} games={len(jobs)} workers={args.workers}",
        flush=True,
    )
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_one, args, job) for job in jobs]
        with manifest_path.open("a", encoding="utf-8") as manifest:
            for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001 - preserve/report other games
                    record = {"status": "failed", "error": repr(exc)}
                failed += record["status"] == "failed"
                manifest.write(json.dumps(record) + "\n")
                manifest.flush()
                print(f"batch_progress {count}/{len(jobs)} {json.dumps(record)}", flush=True)
    print(f"batch_complete failed={failed} manifest={manifest_path}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
