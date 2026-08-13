"""Run paired hidden-commitment games under the validated two-game cap."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_hidden_commitment_game.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--controllers", nargs="+", required=True)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--games-per-controller", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--maps", nargs="+", default=["PortAleksanderLE", "KairosJunctionLE"])
    parser.add_argument(
        "--branches",
        nargs="+",
        choices=("roach_ravager", "mutalisk", "ling_flood"),
        help="Optional deterministic branch cycle; default derives branch from seed",
    )
    parser.add_argument("--seed-start", type=int, default=20_000)
    parser.add_argument("--phase-prefix", required=True)
    parser.add_argument("--max-game-seconds", type=int, default=1_500)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--belief-max-scouts", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def destination(args, controller: str, seed: int, branch: str, map_name: str) -> Path:
    phase = f"{args.phase_prefix}_{controller}"
    game_id = f"{phase}-{controller}-{branch}-{map_name}-s{seed:05d}"
    return ROOT / "data" / "raw" / "hidden_commitment" / phase / f"{game_id}.json"


def seeded_branch(seed: int) -> str:
    # Avoid importing numpy solely to mirror Generator.integers: ask the runner's
    # stable resolver in the bot environment would be costly, so derive the saved
    # filename after completion when checking. Existing output is located by seed.
    import numpy as np

    names = ("roach_ravager", "mutalisk", "ling_flood")
    return names[int(np.random.default_rng(seed).integers(3))]


def run_one(args, job: tuple[str, int, str, str]) -> dict:
    controller, seed, map_name, branch = job
    target = destination(args, controller, seed, branch, map_name)
    if target.exists() and not args.overwrite:
        payload = json.loads(target.read_text(encoding="utf-8"))
        return {
            "status": "skipped",
            "controller": controller,
            "seed": seed,
            "branch": branch,
            "map": map_name,
            "result": payload["metadata"]["result"],
        }
    phase = f"{args.phase_prefix}_{controller}"
    log_path = ROOT / "outputs" / "logs" / "hidden_commitment" / phase / f"s{seed:05d}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(RUNNER),
        "--controller",
        controller,
        "--map",
        map_name,
        "--branch",
        branch,
        "--seed",
        str(seed),
        "--phase",
        phase,
        "--max-game-seconds",
        str(args.max_game_seconds),
        "--device",
        args.device,
        "--belief-max-scouts",
        str(args.belief_max_scouts),
    ]
    if controller == "belief":
        if args.artifact is None:
            return {"status": "failed", "error": "belief requires --artifact"}
        command.extend(["--artifact", str(args.artifact)])
    started = time.perf_counter()
    completed = None
    for attempt in range(1, 4):
        with log_path.open("a" if attempt > 1 else "w", encoding="utf-8") as log:
            if attempt > 1:
                log.write(f"\n===== retry {attempt} =====\n")
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(600, args.max_game_seconds * 2),
                check=False,
            )
        if completed.returncode == 0 and target.exists():
            break
        time.sleep(2 * attempt)
    assert completed is not None
    record = {
        "status": "complete" if completed.returncode == 0 and target.exists() else "failed",
        "controller": controller,
        "seed": seed,
        "branch": branch,
        "map": map_name,
        "returncode": completed.returncode,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "log": str(log_path),
    }
    if target.exists():
        payload = json.loads(target.read_text(encoding="utf-8"))
        record["result"] = payload["metadata"]["result"]
        record["decisions"] = len(payload["transitions"])
    return record


def main() -> None:
    args = parse_args()
    if not 1 <= args.workers <= 2:
        raise SystemExit("--workers must be 1 or 2; each game launches two SC2 clients")
    jobs = []
    for index in range(args.games_per_controller):
        seed = args.seed_start + index
        map_name = args.maps[index % len(args.maps)]
        branch = (
            args.branches[index % len(args.branches)]
            if args.branches
            else seeded_branch(seed)
        )
        jobs.extend((controller, seed, map_name, branch) for controller in args.controllers)
    manifest = (
        ROOT / "outputs" / "logs" / "hidden_commitment" / args.phase_prefix / "manifest.jsonl"
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    print(f"tournament_start jobs={len(jobs)} workers={args.workers}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_one, args, job) for job in jobs]
        with manifest.open("a", encoding="utf-8") as handle:
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001
                    record = {"status": "failed", "error": repr(exc)}
                failed += record["status"] == "failed"
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                print(f"tournament_progress {index}/{len(jobs)} {json.dumps(record)}", flush=True)
    print(f"tournament_complete failed={failed} manifest={manifest}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
