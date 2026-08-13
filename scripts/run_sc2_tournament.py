"""Run paired model-controller tournaments under one global SC2 concurrency cap."""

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
    parser.add_argument("--entries", nargs="+", required=True, help="label=artifact pairs")
    parser.add_argument("--games-per-entry", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--opponents", nargs="+", default=["macro_roach", "roach_hydra", "mutalisk"])
    parser.add_argument("--maps", nargs="+", default=["PortAleksanderLE", "KairosJunctionLE"])
    parser.add_argument("--seed-start", type=int, default=5000)
    parser.add_argument("--phase-prefix", required=True)
    parser.add_argument("--max-game-seconds", type=int, default=720)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--disable-scouting-for",
        nargs="*",
        default=[],
        metavar="LABEL",
        help="Entry labels whose selected scout action should not execute a scan",
    )
    return parser.parse_args()


def parse_entries(values: list[str]) -> dict[str, Path]:
    entries = {}
    for value in values:
        label, separator, artifact = value.partition("=")
        if not separator:
            raise SystemExit(f"Entry must be label=artifact: {value}")
        entries[label] = Path(artifact)
    return entries


def run_job(args, job: tuple[str, Path, int, str, str]) -> dict:
    label, artifact, seed, opponent, map_name = job
    phase = f"{args.phase_prefix}_{label}"
    game_id = f"{phase}-model-{opponent}-{map_name}-s{seed:05d}"
    destination = ROOT / "data" / "raw" / "bot_rollouts" / phase / f"{game_id}.json"
    if destination.exists():
        payload = json.loads(destination.read_text(encoding="utf-8"))
        return {
            "label": label,
            "seed": seed,
            "opponent": opponent,
            "map": map_name,
            "status": "skipped",
            "result": payload["metadata"]["result"],
        }
    log_path = ROOT / "outputs" / "logs" / "bot_games" / phase / f"{game_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(RUNNER),
        "--controller",
        "model",
        "--artifact",
        str(artifact),
        "--opponent",
        opponent,
        "--map",
        map_name,
        "--seed",
        str(seed),
        "--phase",
        phase,
        "--max-game-seconds",
        str(args.max_game_seconds),
        "--device",
        args.device,
    ]
    if label in args.disable_scouting_for:
        command.append("--disable-scouting")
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
                timeout=max(300, args.max_game_seconds * 2),
                check=False,
            )
        if completed.returncode == 0 and destination.exists():
            break
        time.sleep(2 * attempt)
    assert completed is not None
    record = {
        "label": label,
        "seed": seed,
        "opponent": opponent,
        "map": map_name,
        "status": "complete" if completed.returncode == 0 and destination.exists() else "failed",
        "returncode": completed.returncode,
        "wall_seconds": round(time.perf_counter() - started, 2),
    }
    if destination.exists():
        payload = json.loads(destination.read_text(encoding="utf-8"))
        record["result"] = payload["metadata"]["result"]
    return record


def main() -> None:
    args = parse_args()
    if not 1 <= args.workers <= 2:
        raise SystemExit("--workers must be 1 or 2; two games already launch four SC2 clients")
    entries = parse_entries(args.entries)
    unknown_disabled = set(args.disable_scouting_for) - set(entries)
    if unknown_disabled:
        raise SystemExit(
            "--disable-scouting-for contains unknown labels: "
            + ", ".join(sorted(unknown_disabled))
        )
    contexts = list(itertools.product(args.opponents, args.maps))
    jobs = []
    # Interleave controller entries within each paired seed/context.
    for index in range(args.games_per_entry):
        opponent, map_name = contexts[index % len(contexts)]
        seed = args.seed_start + index
        jobs.extend(
            (label, artifact, seed, opponent, map_name)
            for label, artifact in entries.items()
        )
    manifest_path = (
        ROOT / "outputs" / "logs" / "bot_games" / args.phase_prefix / "manifest.jsonl"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    print(
        f"tournament_start entries={list(entries)} jobs={len(jobs)} workers={args.workers}",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_job, args, job) for job in jobs]
        with manifest_path.open("a", encoding="utf-8") as manifest:
            for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
                try:
                    record = future.result()
                except Exception as exc:  # noqa: BLE001 - preserve/report other games
                    record = {"status": "failed", "error": repr(exc)}
                failed += record["status"] == "failed"
                manifest.write(json.dumps(record) + "\n")
                manifest.flush()
                print(f"tournament_progress {index}/{len(jobs)} {json.dumps(record)}", flush=True)
    print(f"tournament_complete failed={failed} manifest={manifest_path}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
