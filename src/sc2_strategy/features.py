"""Convert normalized replays into temporal strategic-state and policy tables."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .replay import ReplayRecord, load_alphastar, load_sc2egset

LOOPS_PER_SECOND = 22.4

TOWNHALLS = {
    "CommandCenter",
    "OrbitalCommand",
    "PlanetaryFortress",
    "Nexus",
    "Hatchery",
    "Lair",
    "Hive",
}
GAS = {"Refinery", "Assimilator", "Extractor", "RichRefinery", "RichAssimilator", "RichExtractor"}
SUPPLY = {"SupplyDepot", "SupplyDepotLowered", "Pylon", "Overlord", "Overseer"}
WORKERS = {"SCV", "Probe", "Drone", "MULE"}
PRODUCTION = {
    "Barracks",
    "Factory",
    "Starport",
    "Gateway",
    "WarpGate",
    "RoboticsFacility",
    "Stargate",
    "Hatchery",
    "Lair",
    "Hive",
}
TECH = {
    "EngineeringBay",
    "Armory",
    "GhostAcademy",
    "FusionCore",
    "BarracksTechLab",
    "FactoryTechLab",
    "StarportTechLab",
    "CyberneticsCore",
    "Forge",
    "TwilightCouncil",
    "TemplarArchive",
    "DarkShrine",
    "RoboticsBay",
    "FleetBeacon",
    "SpawningPool",
    "EvolutionChamber",
    "RoachWarren",
    "BanelingNest",
    "HydraliskDen",
    "LurkerDenMP",
    "InfestationPit",
    "Spire",
    "GreaterSpire",
    "NydusNetwork",
    "UltraliskCavern",
}
DEFENSE = {
    "Bunker",
    "MissileTurret",
    "SensorTower",
    "PhotonCannon",
    "ShieldBattery",
    "SpineCrawler",
    "SporeCrawler",
}
NON_ARMY = (
    TOWNHALLS
    | GAS
    | SUPPLY
    | WORKERS
    | PRODUCTION
    | TECH
    | DEFENSE
    | {
        "Larva",
        "Egg",
        "Cocoon",
        "Broodling",
        "Interceptor",
        "AdeptPhaseShift",
        "KD8Charge",
        "AutoTurret",
        "CreepTumor",
        "CreepTumorBurrowed",
        "CreepTumorQueen",
    }
)
EPHEMERAL_UNITS = {
    "AdeptPhaseShift",
    "AutoTurret",
    "Broodling",
    "BroodlingEscort",
    "DisruptorPhased",
    "Cocoon",
    "CreepTumor",
    "CreepTumorBurrowed",
    "CreepTumorQueen",
    "Egg",
    "ForceField",
    "Interceptor",
    "KD8Charge",
    "Larva",
    "LocustMP",
    "LocustMPPrecursor",
    "Nuke",
    "OracleStasisTrap",
    "ParasiticBombDummy",
    "ParasiticBombRelayDummy",
    "PointDefenseDrone",
    "RavenRepairDrone",
    "InfestedTerran",
    "InfestedTerranEgg",
}

STAT_MAP = {
    "scoreValueMineralsCurrent": "minerals_current",
    "scoreValueVespeneCurrent": "gas_current",
    "scoreValueMineralsCollectionRate": "minerals_rate",
    "scoreValueVespeneCollectionRate": "gas_rate",
    "scoreValueWorkersActiveCount": "workers_active",
    "scoreValueFoodUsed": "food_used",
    "scoreValueFoodMade": "food_made",
    "scoreValueMineralsUsedCurrentArmy": "minerals_army",
    "scoreValueVespeneUsedCurrentArmy": "gas_army",
    "scoreValueMineralsUsedCurrentEconomy": "minerals_economy",
    "scoreValueVespeneUsedCurrentEconomy": "gas_economy",
    "scoreValueMineralsUsedCurrentTechnology": "minerals_technology",
    "scoreValueVespeneUsedCurrentTechnology": "gas_technology",
    "scoreValueMineralsUsedInProgressArmy": "minerals_progress_army",
    "scoreValueVespeneUsedInProgressArmy": "gas_progress_army",
    "scoreValueMineralsUsedInProgressEconomy": "minerals_progress_economy",
    "scoreValueVespeneUsedInProgressEconomy": "gas_progress_economy",
    "scoreValueMineralsUsedInProgressTechnology": "minerals_progress_technology",
    "scoreValueVespeneUsedInProgressTechnology": "gas_progress_technology",
    "scoreValueMineralsUsedActiveForces": "minerals_active",
    "scoreValueVespeneUsedActiveForces": "gas_active",
    "scoreValueMineralsLostArmy": "minerals_lost_army",
    "scoreValueVespeneLostArmy": "gas_lost_army",
    "scoreValueMineralsKilledArmy": "minerals_killed_army",
    "scoreValueVespeneKilledArmy": "gas_killed_army",
    "scoreValueMineralsKilledEconomy": "minerals_killed_economy",
    "scoreValueVespeneKilledEconomy": "gas_killed_economy",
}


def canonical_unit(name: str) -> str:
    exact = {
        "VikingAssault": "Viking",
        "VikingFighter": "Viking",
        "SiegeTankSieged": "SiegeTank",
        "LiberatorAG": "Liberator",
        "WarpPrismPhasing": "WarpPrism",
        "ObserverSiegeMode": "Observer",
        "ThorAP": "Thor",
        "HellionTank": "Hellbat",
        "OverseerOversightMode": "Overseer",
        "SupplyDepotLowered": "SupplyDepot",
        "ExtractorRich": "RichExtractor",
        "RefineryRich": "RichRefinery",
        "AssimilatorRich": "RichAssimilator",
    }
    if name in exact:
        return exact[name]
    if name.endswith("Flying") and name[:-6] in {
        "Barracks",
        "Factory",
        "Starport",
        "CommandCenter",
        "OrbitalCommand",
    }:
        return name[:-6]
    if name.endswith("Burrowed"):
        return name[:-8]
    if name.startswith("Changeling"):
        return "Changeling"
    return name


def excluded_unit(name: str) -> bool:
    return (
        not name
        or name in EPHEMERAL_UNITS
        or name.startswith(("Beacon", "InvisibleTarget", "Reward", "Dummy"))
    )


def _tag(event: dict[str, Any]) -> tuple[int, int]:
    return int(event.get("unitTagIndex", -1)), int(event.get("unitTagRecycle", -1))


def _stats(raw: dict[str, Any], corpus: str) -> dict[str, float]:
    result = {}
    for source, destination in STAT_MAP.items():
        value = float(raw.get(source, 0) or 0)
        if destination in {"food_used", "food_made"} and (
            corpus == "alphastar_bnet" or value > 1000
        ):
            value /= 4096
        result[f"s_{destination}"] = value
    return result


def _player_rows(record: ReplayRecord) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(record.players) != 2:
        return [], []
    base_game = {
        "game_id": record.game_id,
        "corpus": record.corpus,
        "tournament": record.tournament,
        "year": int(record.tournament[:4]),
        "version": record.version,
        "map_name": record.map_name,
        "duration_s": record.elapsed_loops / LOOPS_PER_SECOND,
        "agent_stage": record.agent_stage,
    }
    game = base_game | {
        "player_1": record.players[0]["nickname"],
        "player_2": record.players[1]["nickname"],
        "race_1": record.players[0]["race"],
        "race_2": record.players[1]["race"],
    }
    rows = []
    for player, opponent in zip(record.players, reversed(record.players)):
        rows.append(
            base_game
            | player
            | {
                "opponent_id": opponent["player_id"],
                "opponent_key": opponent["player_key"],
                "opponent_name": opponent["nickname"],
                "opponent_race": opponent["race"],
                "matchup": f"{player['race'][0]}v{opponent['race'][0]}",
                "won": player["result"] == "Win",
            }
        )
    return [game], rows


def extract_features(record: ReplayRecord, step_seconds: int = 30, max_seconds: int = 1200):
    games, players = _player_rows(record)
    if not players or record.elapsed_loops < 90 * LOOPS_PER_SECOND:
        return games, players, [], []

    player_ids = {row["player_id"] for row in players}
    user_to_player = {row["user_id"]: row["player_id"] for row in players}
    player_meta = {row["player_id"]: row for row in players}
    units: dict[tuple[int, int], dict[str, Any]] = {}
    last_stats: dict[int, dict[str, float]] = {player_id: {} for player_id in player_ids}
    upgrades: dict[int, set[str]] = {player_id: set() for player_id in player_ids}
    action = {
        player_id: Counter(cmd=0, camera=0, selection=0, control_group=0, camera_distance=0.0)
        for player_id in player_ids
    }
    last_camera: dict[int, tuple[float, float]] = {}
    milestones: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []

    tracker = sorted(record.tracker_events, key=lambda event: event.get("loop", 0))
    game_events = sorted(record.game_events, key=lambda event: event.get("loop", 0))
    tracker_index = 0
    game_index = 0
    end_seconds = min(max_seconds, int(record.elapsed_loops / LOOPS_PER_SECOND))
    grid = range(step_seconds, end_seconds + 1, step_seconds)

    def add_milestone(player_id: int, loop: int, kind: str, item: str) -> None:
        if (
            player_id not in player_ids
            or loop <= 0
            or not item
            or item.startswith(("Reward", "Spray"))
            or item == "GameHeartActive"
        ):
            return
        milestones.append(
            {
                "game_id": record.game_id,
                "player_id": player_id,
                "time_s": loop / LOOPS_PER_SECOND,
                "kind": kind,
                "item": canonical_unit(item),
                "race": player_meta[player_id]["race"],
                "opponent_race": player_meta[player_id]["opponent_race"],
                "nickname": player_meta[player_id]["nickname"],
                "corpus": record.corpus,
                "tournament": record.tournament,
            }
        )

    def apply_tracker(event: dict[str, Any]) -> None:
        kind = event.get("evtTypeName")
        loop = int(event.get("loop", 0))
        if kind == "UnitBorn":
            owner = int(event.get("upkeepPlayerId", event.get("controlPlayerId", 0)) or 0)
            name = canonical_unit(event.get("unitTypeName", ""))
            if excluded_unit(name):
                return
            units[_tag(event)] = {"owner": owner, "type": name, "complete": True}
            add_milestone(owner, loop, "born", name)
        elif kind == "UnitInit":
            owner = int(event.get("upkeepPlayerId", event.get("controlPlayerId", 0)) or 0)
            name = canonical_unit(event.get("unitTypeName", ""))
            if excluded_unit(name):
                return
            units[_tag(event)] = {"owner": owner, "type": name, "complete": False}
            add_milestone(owner, loop, "start", name)
        elif kind == "UnitDone":
            unit = units.get(_tag(event))
            if unit:
                unit["complete"] = True
                add_milestone(unit["owner"], loop, "done", unit["type"])
        elif kind == "UnitDied":
            units.pop(_tag(event), None)
        elif kind == "UnitTypeChange":
            unit = units.get(_tag(event))
            new_name = canonical_unit(event.get("unitTypeName", ""))
            if unit:
                old_name = unit["type"]
                if excluded_unit(new_name):
                    units.pop(_tag(event), None)
                else:
                    unit["type"] = new_name
                if not excluded_unit(new_name) and new_name != old_name:
                    add_milestone(unit["owner"], loop, "morph", new_name)
        elif kind == "PlayerStats":
            player_id = int(event.get("playerId", 0) or 0)
            if player_id in player_ids:
                last_stats[player_id] = _stats(event.get("stats", {}), record.corpus)
        elif kind == "Upgrade":
            player_id = int(event.get("playerId", 0) or 0)
            name = event.get("upgradeTypeName", "")
            if (
                player_id in player_ids
                and name not in upgrades[player_id]
                and not name.startswith(("Reward", "Spray"))
                and name != "GameHeartActive"
            ):
                upgrades[player_id].add(name)
                add_milestone(player_id, loop, "upgrade", name)

    def apply_game(event: dict[str, Any]) -> None:
        user = event.get("userid", {}).get("userId")
        player_id = user_to_player.get(user)
        if player_id is None:
            return
        kind = event.get("evtTypeName")
        if kind == "Cmd":
            action[player_id]["cmd"] += 1
        elif kind == "CameraUpdate":
            action[player_id]["camera"] += 1
            target = event.get("target") or {}
            if "x" in target and "y" in target:
                point = float(target["x"]), float(target["y"])
                previous = last_camera.get(player_id)
                if previous:
                    action[player_id]["camera_distance"] += math.dist(previous, point)
                last_camera[player_id] = point
        elif kind == "SelectionDelta":
            action[player_id]["selection"] += 1
        elif kind == "ControlGroupUpdate":
            action[player_id]["control_group"] += 1

    for time_s in grid:
        loop = int(time_s * LOOPS_PER_SECOND)
        while tracker_index < len(tracker) and tracker[tracker_index].get("loop", 0) <= loop:
            apply_tracker(tracker[tracker_index])
            tracker_index += 1
        while game_index < len(game_events) and game_events[game_index].get("loop", 0) <= loop:
            apply_game(game_events[game_index])
            game_index += 1
        for player_id in sorted(player_ids):
            counts = Counter(
                unit["type"]
                for unit in units.values()
                if unit["owner"] == player_id and unit["complete"] and unit["type"]
            )
            army_types = {name: count for name, count in counts.items() if name not in NON_ARMY}
            army_total = sum(army_types.values())
            entropy = 0.0
            if army_total:
                entropy = -sum(
                    (count / army_total) * math.log(count / army_total)
                    for count in army_types.values()
                )
            row = {
                key: value
                for key, value in player_meta[player_id].items()
                if key not in {"duration_s"}
            }
            row.update(
                {
                    "time_s": time_s,
                    "time_fraction": time_s / (record.elapsed_loops / LOOPS_PER_SECOND),
                    "n_bases": sum(counts[name] for name in TOWNHALLS),
                    "n_gas": sum(counts[name] for name in GAS),
                    "n_production": sum(counts[name] for name in PRODUCTION),
                    "n_tech": sum(counts[name] for name in TECH),
                    "n_defense": sum(counts[name] for name in DEFENSE),
                    "n_army_units": army_total,
                    "army_type_entropy": entropy,
                    "n_upgrades": len(upgrades[player_id]),
                    "a_cmd_cum": action[player_id]["cmd"],
                    "a_camera_cum": action[player_id]["camera"],
                    "a_selection_cum": action[player_id]["selection"],
                    "a_control_group_cum": action[player_id]["control_group"],
                    "a_camera_distance_cum": action[player_id]["camera_distance"],
                }
            )
            row.update(last_stats[player_id])
            row.update({f"u_{_column(name)}": count for name, count in counts.items()})
            snapshots.append(row)

    return games, players, snapshots, milestones


def _column(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def process_path(path: str, step_seconds: int = 30, max_seconds: int = 1200):
    replay = load_alphastar(path) if path.lower().endswith(".sc2replay") else load_sc2egset(path)
    return extract_features(replay, step_seconds=step_seconds, max_seconds=max_seconds)
