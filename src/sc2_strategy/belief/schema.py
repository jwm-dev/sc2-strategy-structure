"""Fixed action and feature schemas for the first controlled TvZ experiment."""

from __future__ import annotations

from enum import IntEnum


class MacroAction(IntEnum):
    """Nonexclusive intent selected for the next 30-second macro interval."""

    ECONOMY = 0
    PRODUCTION = 1
    TECH = 2
    DEFENSE = 3
    PRESSURE = 4
    SCOUT = 5


MACRO_ACTIONS = tuple(action.name.lower() for action in MacroAction)
DECISION_INTERVAL_SECONDS = 30
DECISION_START_SECONDS = 120
MAX_GAME_SECONDS = 900

TERRAN_UNIT_GROUPS: dict[str, tuple[str, ...]] = {
    "worker": ("SCV",),
    "base": ("COMMANDCENTER", "ORBITALCOMMAND", "PLANETARYFORTRESS"),
    "gas": ("REFINERY", "REFINERYRICH"),
    "supply": ("SUPPLYDEPOT", "SUPPLYDEPOTLOWERED", "SUPPLYDEPOTDROP"),
    "barracks": ("BARRACKS", "BARRACKSFLYING"),
    "factory": ("FACTORY", "FACTORYFLYING"),
    "starport": ("STARPORT", "STARPORTFLYING"),
    "bio_tech": ("ENGINEERINGBAY", "GHOSTACADEMY"),
    "mech_tech": ("ARMORY", "FUSIONCORE"),
    "static_defense": ("BUNKER", "MISSILETURRET", "SENSORTOWER"),
    "marine": ("MARINE",),
    "marauder": ("MARAUDER",),
    "reaper": ("REAPER",),
    "hellion": ("HELLION", "HELLIONTANK"),
    "mine": ("WIDOWMINE", "WIDOWMINEBURROWED"),
    "tank": ("SIEGETANK", "SIEGETANKSIEGED"),
    "cyclone": ("CYCLONE",),
    "thor": ("THOR", "THORAP"),
    "medivac": ("MEDIVAC",),
    "viking": ("VIKINGFIGHTER", "VIKINGASSAULT"),
    "liberator": ("LIBERATOR", "LIBERATORAG"),
    "raven": ("RAVEN",),
    "banshee": ("BANSHEE",),
    "battlecruiser": ("BATTLECRUISER",),
}

ZERG_UNIT_GROUPS: dict[str, tuple[str, ...]] = {
    "worker": ("DRONE", "DRONEBURROWED"),
    "base": ("HATCHERY", "LAIR", "HIVE"),
    "gas": ("EXTRACTOR", "EXTRACTORRICH"),
    "supply": ("OVERLORD", "OVERLORDTRANSPORT", "OVERSEER", "OVERSEERSIEGEMODE"),
    "pool": ("SPAWNINGPOOL",),
    "roach_tech": ("ROACHWARREN",),
    "bane_tech": ("BANELINGNEST",),
    "hydra_tech": ("HYDRALISKDEN", "LURKERDENMP"),
    "air_tech": ("SPIRE", "GREATERSPIRE"),
    "other_tech": ("EVOLUTIONCHAMBER", "INFESTATIONPIT", "ULTRALISKCAVERN"),
    "static_defense": ("SPINECRAWLER", "SPORECRAWLER"),
    "queen": ("QUEEN", "QUEENBURROWED"),
    "zergling": ("ZERGLING", "ZERGLINGBURROWED"),
    "baneling": ("BANELING", "BANELINGBURROWED"),
    "roach": ("ROACH", "ROACHBURROWED"),
    "ravager": ("RAVAGER", "RAVAGERBURROWED"),
    "hydralisk": ("HYDRALISK", "HYDRALISKBURROWED"),
    "lurker": ("LURKERMP", "LURKERMPBURROWED"),
    "mutalisk": ("MUTALISK",),
    "corruptor": ("CORRUPTOR",),
    "broodlord": ("BROODLORD",),
    "infestor": ("INFESTOR", "INFESTORBURROWED"),
    "ultralisk": ("ULTRALISK", "ULTRALISKBURROWED"),
    "viper": ("VIPER",),
}

PLAYER_SCALARS = (
    "minerals",
    "vespene",
    "supply_used",
    "supply_cap",
    "supply_army",
    "supply_workers",
    "idle_workers",
    "army_minerals",
    "army_gas",
    "structure_minerals",
    "structure_gas",
    "unit_health",
    "unit_energy",
    "upgrade_count",
    "collected_minerals",
    "collected_gas",
    "killed_minerals",
    "killed_gas",
    "lost_minerals",
    "lost_gas",
)

VISIBILITY_FEATURES = (
    "enemy_main_visible",
    "enemy_natural_visible",
    "visible_expansion_fraction",
    "visible_enemy_units",
    "visible_enemy_structures",
    "snapshot_enemy_structures",
    "orbital_scan_energy",
)

PAIR_FEATURES = (
    "army_centroid_distance",
    "enemy_army_to_own_main",
    "own_army_to_enemy_main",
    "army_value_advantage",
    "worker_advantage",
    "base_advantage",
    "resource_advantage",
)


def player_feature_names(prefix: str, groups: dict[str, tuple[str, ...]]) -> list[str]:
    return [f"{prefix}_{name}" for name in PLAYER_SCALARS] + [
        f"{prefix}_count_{name}" for name in groups
    ]


OBSERVATION_FEATURE_NAMES = (
    ["time_fraction"]
    + player_feature_names("own", TERRAN_UNIT_GROUPS)
    + [f"enemy_visible_count_{name}" for name in ZERG_UNIT_GROUPS]
    + [f"enemy_snapshot_count_{name}" for name in ZERG_UNIT_GROUPS]
    + list(VISIBILITY_FEATURES)
)

PRIVILEGED_FEATURE_NAMES = (
    ["time_fraction"]
    + player_feature_names("own", TERRAN_UNIT_GROUPS)
    + player_feature_names("opponent", ZERG_UNIT_GROUPS)
    + list(PAIR_FEATURES)
)

OPPONENT_COMMITMENT_NAMES = (
    "expand",
    "roach",
    "hydra",
    "air",
    "melee",
    "static_defense",
)
