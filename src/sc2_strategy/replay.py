"""Replay loaders that normalize SC2EGSet JSON and raw s2protocol events."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _install_imp_compat() -> None:
    """Provide the two removed ``imp`` functions still used by s2protocol.

    s2protocol is the official Blizzard protocol implementation, but its dynamic
    protocol loader still imports ``imp``, which Python 3.13 removed.
    """
    if "imp" in sys.modules:
        return
    module = types.ModuleType("imp")

    def find_module(name: str, paths: list[str]):
        path = Path(paths[0]) / f"{name}.py"
        return path.open("rb"), str(path), (".py", "rb", 1)

    def load_module(name: str, fp, pathname: str, description):
        del fp, description
        spec = importlib.util.spec_from_file_location(name, pathname)
        if spec is None or spec.loader is None:
            raise ImportError(name)
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[name] = loaded
        spec.loader.exec_module(loaded)
        return loaded

    module.find_module = find_module  # type: ignore[attr-defined]
    module.load_module = load_module  # type: ignore[attr-defined]
    sys.modules["imp"] = module


@dataclass
class ReplayRecord:
    game_id: str
    corpus: str
    tournament: str
    version: str
    map_name: str
    elapsed_loops: int
    players: list[dict[str, Any]]
    tracker_events: list[dict[str, Any]]
    game_events: list[dict[str, Any]]
    agent_stage: str = ""


def load_sc2egset(path: str | Path) -> ReplayRecord:
    path = Path(path)
    data = orjson.loads(path.read_bytes())
    players = []
    for toon, player in data.get("ToonPlayerDescMap", {}).items():
        players.append(
            {
                "player_id": int(player["playerID"]),
                "user_id": int(player["userID"]),
                "player_key": toon,
                "nickname": player.get("nickname", "Unknown"),
                "race": _race(player.get("race", "")),
                "result": player.get("result", "Unknown"),
                "is_bot": False,
                "apm_reported": player.get("APM", 0),
                "sq_reported": player.get("SQ", 0),
            }
        )
    tournament = path.parents[1].name
    return ReplayRecord(
        game_id=path.name.split(".SC2Replay", 1)[0],
        corpus="human_pro",
        tournament=tournament,
        version=data.get("metadata", {}).get(
            "gameVersion", data.get("header", {}).get("version", "")
        ),
        map_name=data.get("metadata", {}).get("mapName", ""),
        elapsed_loops=int(data.get("header", {}).get("elapsedGameLoops", 0)),
        players=sorted(players, key=lambda item: item["player_id"]),
        tracker_events=data.get("trackerEvents", []),
        game_events=data.get("gameEvents", []),
    )


def load_alphastar(path: str | Path) -> ReplayRecord:
    _install_imp_compat()
    from mpyq import MPQArchive
    from s2protocol.versions import build, latest

    path = Path(path)
    archive = MPQArchive(str(path))
    header = latest().decode_replay_header(archive.header["user_data_header"]["content"])
    version = header["m_version"]
    protocol = build(version["m_baseBuild"])
    details = protocol.decode_replay_details(archive.read_file("replay.details"))
    tracker_raw = list(
        protocol.decode_replay_tracker_events(archive.read_file("replay.tracker.events"))
    )
    game_raw = list(protocol.decode_replay_game_events(archive.read_file("replay.game.events")))

    setup = {
        int(event["m_slotId"]): (int(event["m_playerId"]), int(event["m_userId"]))
        for event in tracker_raw
        if event["_event"].endswith("SPlayerSetupEvent")
    }
    players = []
    for slot, raw in enumerate(details["m_playerList"]):
        player_id, user_id = setup.get(slot, (slot + 1, slot))
        nickname = _text(raw["m_name"])
        result_code = raw.get("m_result")
        players.append(
            {
                "player_id": player_id,
                "user_id": user_id,
                "player_key": f"alphastar-pack:{nickname}",
                "nickname": nickname,
                "race": _race(_text(raw["m_race"])),
                "result": {1: "Win", 2: "Loss", 0: "Tie"}.get(result_code, "Unknown"),
                "is_bot": nickname.lower() == "alphastar",
                "apm_reported": 0,
                "sq_reported": 0,
            }
        )

    relative = path.as_posix().split("replays_paper_ready/", 1)[-1].split("/")
    stage = relative[0] if len(relative) > 1 else "Unknown"
    title = _text(details.get("m_title", b""))
    tracker = [_normalize_tracker(event) for event in tracker_raw]
    game = [_normalize_game(event) for event in game_raw]
    version_text = ".".join(
        str(version[key]) for key in ("m_major", "m_minor", "m_revision", "m_build")
    )
    return ReplayRecord(
        game_id=f"alphastar-{path.stem}",
        corpus="alphastar_bnet",
        tournament="2019_AlphaStar_BattleNet",
        version=version_text,
        map_name=title,
        elapsed_loops=int(header["m_elapsedGameLoops"]),
        players=sorted(players, key=lambda item: item["player_id"]),
        tracker_events=tracker,
        game_events=game,
        agent_stage=stage,
    )


def _race(value: str) -> str:
    value = value.lower()
    if value.startswith("terr"):
        return "Terran"
    if value.startswith("prot"):
        return "Protoss"
    if value.startswith("zerg"):
        return "Zerg"
    return value.title() or "Unknown"


def _event_type(raw_name: str) -> str:
    name = raw_name.rsplit(".", 1)[-1]
    name = name.removeprefix("S")
    name = name.removesuffix("Event")
    return name


def _normalize_tracker(raw: dict[str, Any]) -> dict[str, Any]:
    kind = _event_type(raw["_event"])
    event: dict[str, Any] = {"evtTypeName": kind, "loop": int(raw["_gameloop"])}
    aliases = {
        "m_playerId": "playerId",
        "m_userId": "userId",
        "m_slotId": "slotId",
        "m_controlPlayerId": "controlPlayerId",
        "m_upkeepPlayerId": "upkeepPlayerId",
        "m_unitTagIndex": "unitTagIndex",
        "m_unitTagRecycle": "unitTagRecycle",
        "m_killerPlayerId": "killerPlayerId",
        "m_x": "x",
        "m_y": "y",
        "m_count": "count",
    }
    for old, new in aliases.items():
        if old in raw:
            event[new] = raw[old]
    if "m_unitTypeName" in raw:
        event["unitTypeName"] = _text(raw["m_unitTypeName"])
    if "m_upgradeTypeName" in raw:
        event["upgradeTypeName"] = _text(raw["m_upgradeTypeName"])
    if "m_stats" in raw:
        event["stats"] = {key.removeprefix("m_"): value for key, value in raw["m_stats"].items()}
    return event


def _normalize_game(raw: dict[str, Any]) -> dict[str, Any]:
    event: dict[str, Any] = {
        "evtTypeName": _event_type(raw["_event"]),
        "loop": int(raw["_gameloop"]),
    }
    if "_userid" in raw:
        event["userid"] = {"userId": int(raw["_userid"]["m_userId"])}
    if "m_target" in raw and isinstance(raw["m_target"], dict):
        target = raw["m_target"]
        if "x" in target and "y" in target:
            event["target"] = {"x": target["x"] / 256, "y": target["y"] / 256}
    return event


def dump_debug_record(record: ReplayRecord, destination: str | Path) -> None:
    """Write a small normalized record for parser debugging, not for the main pipeline."""
    Path(destination).write_text(json.dumps(record.__dict__, indent=2), encoding="utf-8")
