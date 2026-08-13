"""Legal-observation and privileged-state extraction from live SC2 games."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any

import numpy as np
from google.protobuf.json_format import MessageToDict
from sc2.ids.unit_typeid import UnitTypeId

from .schema import (
    MAX_GAME_SECONDS,
    OBSERVATION_FEATURE_NAMES,
    OPPONENT_COMMITMENT_NAMES,
    PAIR_FEATURES,
    PLAYER_SCALARS,
    PRIVILEGED_FEATURE_NAMES,
    TERRAN_UNIT_GROUPS,
    VISIBILITY_FEATURES,
    ZERG_UNIT_GROUPS,
)


def _unit_type_names(group: tuple[str, ...]) -> set[str]:
    return {name for name in group if hasattr(UnitTypeId, name)}


def _count_groups(units: Iterable[Any], groups: dict[str, tuple[str, ...]]) -> dict[str, float]:
    counts = {name: 0.0 for name in groups}
    membership = {name: _unit_type_names(types) for name, types in groups.items()}
    for unit in units:
        unit_name = getattr(getattr(unit, "type_id", None), "name", "")
        for group_name, accepted in membership.items():
            if unit_name in accepted:
                counts[group_name] += 1.0
                break
    return counts


def _score_value(score: Any, name: str) -> float:
    value = getattr(score, name, 0.0)
    return float(value or 0.0)


def _resource_value(ai: Any, units: Iterable[Any]) -> tuple[float, float]:
    minerals = gas = 0.0
    for unit in units:
        try:
            cost = ai.calculate_unit_value(unit.type_id)
        except (KeyError, ValueError):
            continue
        minerals += float(cost.minerals)
        gas += float(cost.vespene)
    return minerals, gas


def extract_player_truth(
    ai: Any,
    groups: dict[str, tuple[str, ...]],
    *,
    include_details: bool = True,
) -> dict[str, Any]:
    """Extract exact features for the player controlling ``ai``."""

    units = list(ai.all_own_units)
    mobile = [unit for unit in units if not unit.is_structure]
    structures = [unit for unit in units if unit.is_structure]
    worker_names = _unit_type_names(groups["worker"])
    workers = [unit for unit in mobile if unit.type_id.name in worker_names]
    army = [unit for unit in mobile if unit.type_id.name not in worker_names]
    army_minerals, army_gas = _resource_value(ai, army)
    structure_minerals, structure_gas = _resource_value(ai, structures)
    score = ai.state.score
    values = {
        "minerals": float(ai.minerals),
        "vespene": float(ai.vespene),
        "supply_used": float(ai.supply_used),
        "supply_cap": float(ai.supply_cap),
        "supply_army": float(ai.supply_army),
        "supply_workers": float(ai.supply_workers),
        "idle_workers": float(sum(unit.is_idle for unit in workers)),
        "army_minerals": army_minerals,
        "army_gas": army_gas,
        "structure_minerals": structure_minerals,
        "structure_gas": structure_gas,
        "unit_health": float(sum(unit.health + unit.shield for unit in units)),
        "unit_energy": float(sum(unit.energy for unit in units)),
        "upgrade_count": float(len(ai.state.upgrades)),
        "collected_minerals": _score_value(score, "collected_minerals"),
        "collected_gas": _score_value(score, "collected_vespene"),
        "killed_minerals": _score_value(score, "killed_minerals"),
        "killed_gas": _score_value(score, "killed_vespene"),
        "lost_minerals": _score_value(score, "lost_minerals"),
        "lost_gas": _score_value(score, "lost_vespene"),
    }
    values.update({f"count_{name}": value for name, value in _count_groups(units, groups).items()})
    return {
        "game_loop": int(ai.state.game_loop),
        "time_s": float(ai.time),
        "values": values,
        "units": [serialize_unit(unit) for unit in units] if include_details else [],
        "upgrades": sorted(int(upgrade.value) for upgrade in ai.state.upgrades),
        "raw_actions": serialize_actions(ai.state.actions) if include_details else [],
        "action_errors": (
            [_to_jsonable(error) for error in ai.state.action_errors]
            if include_details
            else []
        ),
        "effects": [
            MessageToDict(effect._proto, preserving_proto_field_name=True)
            if hasattr(effect, "_proto")
            else _to_jsonable(effect)
            for effect in ai.state.effects
        ]
        if include_details
        else [],
        "dead_unit_tags": [str(tag) for tag in ai.state.dead_units]
        if include_details
        else [],
    }


def _player_vector(snapshot: dict[str, Any], groups: dict[str, tuple[str, ...]]) -> list[float]:
    values = snapshot["values"]
    return [float(values.get(name, 0.0)) for name in PLAYER_SCALARS] + [
        float(values.get(f"count_{name}", 0.0)) for name in groups
    ]


def _visible_enemy(ai: Any) -> tuple[list[Any], list[Any]]:
    units = list(ai.enemy_units)
    structures = list(ai.enemy_structures)
    return units, structures


def _expansion_visibility(ai: Any) -> tuple[float, float, float]:
    locations = list(ai.expansion_locations_list)
    if not locations:
        return 0.0, 0.0, 0.0
    visible = np.asarray([float(ai.is_visible(point)) for point in locations])
    enemy_start = ai.enemy_start_locations[0] if ai.enemy_start_locations else locations[-1]
    ordered = sorted(locations, key=lambda point: point.distance_to(enemy_start))
    main_visible = float(ai.is_visible(ordered[0]))
    natural_visible = float(ai.is_visible(ordered[1])) if len(ordered) > 1 else main_visible
    return main_visible, natural_visible, float(visible.mean())


def legal_observation(ai: Any) -> np.ndarray:
    own = extract_player_truth(ai, TERRAN_UNIT_GROUPS, include_details=False)
    enemy_units, enemy_structures = _visible_enemy(ai)
    visible = [unit for unit in enemy_units + enemy_structures if not unit.is_snapshot]
    snapshots = [unit for unit in enemy_structures if unit.is_snapshot]
    visible_counts = _count_groups(visible, ZERG_UNIT_GROUPS)
    snapshot_counts = _count_groups(snapshots, ZERG_UNIT_GROUPS)
    main_visible, natural_visible, expansion_fraction = _expansion_visibility(ai)
    orbitals = [
        unit
        for unit in ai.townhalls
        if getattr(unit.type_id, "name", "") == "ORBITALCOMMAND"
    ]
    visibility = {
        "enemy_main_visible": main_visible,
        "enemy_natural_visible": natural_visible,
        "visible_expansion_fraction": expansion_fraction,
        "visible_enemy_units": float(sum(not unit.is_snapshot for unit in enemy_units)),
        "visible_enemy_structures": float(sum(not unit.is_snapshot for unit in enemy_structures)),
        "snapshot_enemy_structures": float(len(snapshots)),
        "orbital_scan_energy": float(sum(unit.energy for unit in orbitals)),
    }
    vector = [min(float(ai.time) / MAX_GAME_SECONDS, 1.5)]
    vector.extend(_player_vector(own, TERRAN_UNIT_GROUPS))
    vector.extend(visible_counts[name] for name in ZERG_UNIT_GROUPS)
    vector.extend(snapshot_counts[name] for name in ZERG_UNIT_GROUPS)
    vector.extend(visibility[name] for name in VISIBILITY_FEATURES)
    output = np.asarray(vector, dtype=np.float32)
    if len(output) != len(OBSERVATION_FEATURE_NAMES):
        raise AssertionError((len(output), len(OBSERVATION_FEATURE_NAMES)))
    return output


def legal_api_observation(ai: Any) -> dict[str, Any]:
    """Return the complete raw observation delivered to this legal player client."""

    return MessageToDict(
        ai.state.response_observation.observation,
        preserving_proto_field_name=True,
    )


def _centroid(units: list[dict[str, Any]], army_names: set[str]) -> tuple[float, float] | None:
    selected = [unit for unit in units if unit["type_name"] in army_names]
    if not selected:
        return None
    return (
        float(np.mean([unit["x"] for unit in selected])),
        float(np.mean([unit["y"] for unit in selected])),
    )


def _distance(left: tuple[float, float] | None, right: tuple[float, float] | None) -> float:
    if left is None or right is None:
        return 0.0
    return math.dist(left, right)


def privileged_vector(
    own: dict[str, Any],
    opponent: dict[str, Any],
    own_start: tuple[float, float],
    opponent_start: tuple[float, float],
) -> np.ndarray:
    terran_workers = _unit_type_names(TERRAN_UNIT_GROUPS["worker"])
    zerg_workers = _unit_type_names(ZERG_UNIT_GROUPS["worker"])
    terran_army_groups = {
        "marine",
        "marauder",
        "reaper",
        "hellion",
        "mine",
        "tank",
        "cyclone",
        "thor",
        "medivac",
        "viking",
        "liberator",
        "raven",
        "banshee",
        "battlecruiser",
    }
    zerg_army_groups = {
        "queen",
        "zergling",
        "baneling",
        "roach",
        "ravager",
        "hydralisk",
        "lurker",
        "mutalisk",
        "corruptor",
        "broodlord",
        "infestor",
        "ultralisk",
        "viper",
    }
    own_army_names = {
        name
        for group, types in TERRAN_UNIT_GROUPS.items()
        if group in terran_army_groups
        for name in types
    }
    opp_army_names = {
        name
        for group, types in ZERG_UNIT_GROUPS.items()
        if group in zerg_army_groups
        for name in types
    }
    own_army_names -= terran_workers
    opp_army_names -= zerg_workers
    own_centroid = _centroid(own["units"], own_army_names)
    opp_centroid = _centroid(opponent["units"], opp_army_names)
    own_values = own["values"]
    opp_values = opponent["values"]
    pair = {
        "army_centroid_distance": _distance(own_centroid, opp_centroid),
        "enemy_army_to_own_main": _distance(opp_centroid, own_start),
        "own_army_to_enemy_main": _distance(own_centroid, opponent_start),
        "army_value_advantage": (
            own_values["army_minerals"]
            + 1.5 * own_values["army_gas"]
            - opp_values["army_minerals"]
            - 1.5 * opp_values["army_gas"]
        ),
        "worker_advantage": own_values["count_worker"] - opp_values["count_worker"],
        "base_advantage": own_values["count_base"] - opp_values["count_base"],
        "resource_advantage": (
            own_values["minerals"]
            + 1.5 * own_values["vespene"]
            - opp_values["minerals"]
            - 1.5 * opp_values["vespene"]
        ),
    }
    vector = [min(float(own["time_s"]) / MAX_GAME_SECONDS, 1.5)]
    vector.extend(_player_vector(own, TERRAN_UNIT_GROUPS))
    vector.extend(_player_vector(opponent, ZERG_UNIT_GROUPS))
    vector.extend(pair[name] for name in PAIR_FEATURES)
    output = np.asarray(vector, dtype=np.float32)
    if len(output) != len(PRIVILEGED_FEATURE_NAMES):
        raise AssertionError((len(output), len(PRIVILEGED_FEATURE_NAMES)))
    return output


def opponent_commitments(previous: dict[str, Any], current: dict[str, Any]) -> np.ndarray:
    before = previous["values"]
    after = current["values"]

    def grew(*groups: str) -> float:
        return float(any(after.get(f"count_{name}", 0) > before.get(f"count_{name}", 0) for name in groups))

    values = (
        grew("base"),
        grew("roach_tech", "roach", "ravager"),
        grew("hydra_tech", "hydralisk", "lurker"),
        grew("air_tech", "mutalisk", "corruptor", "broodlord"),
        grew("zergling", "baneling", "ultralisk"),
        grew("static_defense"),
    )
    output = np.asarray(values, dtype=np.float32)
    if len(output) != len(OPPONENT_COMMITMENT_NAMES):
        raise AssertionError
    return output


def shaped_advantage(privileged: np.ndarray) -> float:
    values = dict(zip(PRIVILEGED_FEATURE_NAMES, privileged, strict=True))
    return float(
        values["army_value_advantage"]
        + 35.0 * values["worker_advantage"]
        + 250.0 * values["base_advantage"]
        + 0.1 * values["resource_advantage"]
    )


def serialize_unit(unit: Any) -> dict[str, Any]:
    orders = []
    # Read raw order protos. BurnySC2's convenience ``unit.orders`` resolves every
    # ability through its enum table and can fail on newly added retail abilities;
    # the raw integer is exactly what the training log needs and is version robust.
    for order in unit._proto.orders:
        if order.HasField("target_world_space_pos"):
            serialized_target: Any = [
                float(order.target_world_space_pos.x),
                float(order.target_world_space_pos.y),
            ]
        elif order.target_unit_tag:
            serialized_target = str(order.target_unit_tag)
        else:
            serialized_target = None
        orders.append(
            {
                "ability_id": int(order.ability_id),
                "progress": float(order.progress),
                "target": serialized_target,
            }
        )
    return {
        "tag": str(unit.tag),
        "type_id": int(unit.type_id.value),
        "type_name": unit.type_id.name,
        "x": float(unit.position.x),
        "y": float(unit.position.y),
        "z": float(unit.position3d.z),
        "health": float(unit.health),
        "shield": float(unit.shield),
        "energy": float(unit.energy),
        "build_progress": float(unit.build_progress),
        "is_flying": bool(unit.is_flying),
        "is_burrowed": bool(unit.is_burrowed),
        "is_cloaked": bool(unit.is_cloaked),
        "weapon_cooldown": float(unit.weapon_cooldown),
        "buff_ids": [int(buff) for buff in unit._proto.buff_ids],
        "orders": orders,
        # Preserve the complete raw API unit message as the privileged audit trail.
        # Hand-derived fields above make downstream loading stable and convenient;
        # this message retains attributes that were not selected as teacher targets.
        "raw": MessageToDict(unit._proto, preserving_proto_field_name=True),
    }


def serialize_actions(actions: Iterable[Any]) -> list[dict[str, Any]]:
    output = []
    for action in actions:
        proto = getattr(action, "_proto", action)
        if hasattr(proto, "DESCRIPTOR"):
            output.append(MessageToDict(proto, preserving_proto_field_name=True))
        else:
            serialized = _to_jsonable(action)
            output.append(serialized if isinstance(serialized, dict) else {"value": serialized})
    return output


def _to_jsonable(value: Any) -> Any:
    """Convert BurnySC2 dataclasses, enums, and Point values without string loss."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return {"name": value.name, "value": value.value}
    if hasattr(value, "x") and hasattr(value, "y"):
        coordinates = [float(value.x), float(value.y)]
        if hasattr(value, "z"):
            coordinates.append(float(value.z))
        return coordinates
    if is_dataclass(value):
        return {field.name: _to_jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(item) for item in value]
    return repr(value)
