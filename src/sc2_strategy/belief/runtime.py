"""Live SC2 instrumentation and controlled Terran macro bot.

The two participating BotAI instances publish their exact own-player state into an
in-process hub.  That fusion is privileged training data: observation and belief
controllers receive only :func:`legal_observation` plus their own macro-action
history.  The oracle controller alone is allowed to consume the fused vector.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sc2.data import Result
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId

from .controllers import Controller
from .features import (
    extract_player_truth,
    legal_api_observation,
    legal_observation,
    opponent_commitments,
    privileged_vector,
    shaped_advantage,
)
from .schema import (
    DECISION_INTERVAL_SECONDS,
    DECISION_START_SECONDS,
    TERRAN_UNIT_GROUPS,
    ZERG_UNIT_GROUPS,
    MacroAction,
)


def _apply_retail_api_compatibility(ai: Any) -> None:
    """Alias retail abilities absent from BurnySC2's generated enum table.

    Client 5.0.16 emits order 4135 while a Drone returns some rich-resource
    cargo.  Sharpy only needs the semantic generic return-cargo ability when it
    inspects worker orders, so aliasing to the stable Drone return ability is
    lossless for bot execution while raw logging still preserves integer 4135.
    """

    abilities = ai._game_data.abilities
    aliases = {4135: 1184}
    for retail_id, stable_id in aliases.items():
        if retail_id not in abilities and stable_id in abilities:
            abilities[retail_id] = abilities[stable_id]


@dataclass
class SharedStateHub:
    """Synchronize the exact self-state streams exposed to the two local clients."""

    game_id: str
    snapshots: dict[str, dict[str, Any]] = field(default_factory=dict)
    action_buffers: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"research": [], "opponent": []}
    )
    publish_counts: dict[str, int] = field(
        default_factory=lambda: {"research": 0, "opponent": 0}
    )

    def publish(self, player: str, snapshot: dict[str, Any]) -> None:
        previous = self.snapshots.get(player)
        self.snapshots[player] = snapshot
        self.publish_counts[player] += 1
        # state.actions is normally just the actions observed since the prior API step.
        # Guard against an exact duplicate loop if the framework invokes us twice.
        if previous is None or previous["game_loop"] != snapshot["game_loop"]:
            self.action_buffers[player].extend(snapshot.get("raw_actions", []))

    def latest(self, player: str) -> dict[str, Any] | None:
        return self.snapshots.get(player)

    def drain_actions(self, player: str) -> list[dict[str, Any]]:
        output = self.action_buffers[player]
        self.action_buffers[player] = []
        return output


class TrajectoryRecorder:
    """Close decision intervals into explicit (state, action, next-state) records."""

    SCHEMA_VERSION = 3

    def __init__(
        self,
        hub: SharedStateHub,
        output_path: Path,
        metadata: dict[str, Any],
    ) -> None:
        self.hub = hub
        self.output_path = output_path
        self.metadata = metadata
        self.rows: list[dict[str, Any]] = []
        self.pending: dict[str, Any] | None = None
        self._last_opponent: dict[str, Any] | None = None
        self._finalized = False

    def record_decision(
        self,
        *,
        observation: np.ndarray,
        legal_api: dict[str, Any],
        privileged: np.ndarray,
        own: dict[str, Any],
        opponent: dict[str, Any],
        action: MacroAction,
        previous_action: int,
        policy_info: dict[str, Any],
    ) -> None:
        interval_own_actions = self.hub.drain_actions("research")
        interval_opponent_actions = self.hub.drain_actions("opponent")
        if self.pending is not None:
            self._close_pending(
                observation=observation,
                legal_api=legal_api,
                privileged=privileged,
                own=own,
                opponent=opponent,
                own_actions=interval_own_actions,
                opponent_actions=interval_opponent_actions,
                terminal=False,
                outcome=0.0,
            )

        self.pending = {
            "index": len(self.rows),
            "time_s": own["time_s"],
            "game_loop": own["game_loop"],
            "observation": observation.tolist(),
            "legal_api_observation": legal_api,
            "privileged": privileged.tolist(),
            "own_state": own,
            "opponent_state": opponent,
            "action": int(action),
            "action_name": action.name.lower(),
            "previous_action": int(previous_action),
            "policy_info": policy_info,
            "privileged_loop_lag": int(own["game_loop"] - opponent["game_loop"]),
        }
        self._last_opponent = opponent

    def _close_pending(
        self,
        *,
        observation: np.ndarray,
        legal_api: dict[str, Any],
        privileged: np.ndarray,
        own: dict[str, Any],
        opponent: dict[str, Any],
        own_actions: list[dict[str, Any]],
        opponent_actions: list[dict[str, Any]],
        terminal: bool,
        outcome: float,
    ) -> None:
        assert self.pending is not None
        start_privileged = np.asarray(self.pending["privileged"], dtype=np.float32)
        dense_delta = (shaped_advantage(privileged) - shaped_advantage(start_privileged)) / 2000.0
        dense_reward = float(np.clip(dense_delta, -0.5, 0.5))
        reward = dense_reward + (float(outcome) if terminal else 0.0)
        previous_opponent = self.pending["opponent_state"]
        self.pending.update(
            {
                "next_time_s": own["time_s"],
                "next_game_loop": own["game_loop"],
                "next_observation": observation.tolist(),
                "next_legal_api_observation": legal_api,
                "next_privileged": privileged.tolist(),
                "next_own_state": own,
                "next_opponent_state": opponent,
                "executed_own_api_actions": own_actions,
                "observed_opponent_api_actions": opponent_actions,
                "opponent_commitments": opponent_commitments(
                    previous_opponent, opponent
                ).tolist(),
                "dense_reward": dense_reward,
                "reward": reward,
                "terminal": terminal,
                "outcome": float(outcome),
            }
        )
        self.rows.append(self.pending)
        self.pending = None

    def finalize(
        self,
        result: Result | str,
        terminal_legal_api: dict[str, Any] | None = None,
    ) -> Path:
        if self._finalized:
            return self.output_path
        outcome = 1.0 if str(result).endswith("Victory") else -1.0 if str(result).endswith("Defeat") else 0.0
        own = self.hub.latest("research")
        opponent = self.hub.latest("opponent")
        if self.pending is not None and own is not None and opponent is not None:
            own_start = tuple(self.metadata["research_start"])
            opponent_start = tuple(self.metadata["opponent_start"])
            privileged = privileged_vector(own, opponent, own_start, opponent_start)
            # The legal terminal observation was captured by the research bot on its
            # last API step and stored here during normal play.
            terminal_observation = np.asarray(
                self.metadata.get("last_legal_observation", self.pending["observation"]),
                dtype=np.float32,
            )
            self._close_pending(
                observation=terminal_observation,
                legal_api=terminal_legal_api
                if terminal_legal_api is not None
                else self.pending["legal_api_observation"],
                privileged=privileged,
                own=own,
                opponent=opponent,
                own_actions=self.hub.drain_actions("research"),
                opponent_actions=self.hub.drain_actions("opponent"),
                terminal=True,
                outcome=outcome,
            )

        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "game_id": self.hub.game_id,
            "metadata": {
                **self.metadata,
                "result": str(result),
                "outcome": outcome,
                "decision_count": len(self.rows),
                "publish_counts": self.hub.publish_counts,
                "created_unix": time.time(),
            },
            "transitions": self.rows,
        }
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        temporary.replace(self.output_path)
        self._finalized = True
        return self.output_path


def make_recording_opponent(base_class: type, hub: SharedStateHub):
    """Instantiate a Sharpy opponent while preserving its original scripted plan."""

    class RecordingOpponent(base_class):
        def configure_managers(self):
            managers = super().configure_managers()
            self.client.game_step = 20
            return managers

        async def pre_step_execute(self) -> None:
            await super().pre_step_execute()
            hub.publish("opponent", extract_player_truth(self, ZERG_UNIT_GROUPS))

        async def on_start(self) -> None:
            _apply_retail_api_compatibility(self)
            await super().on_start()

    return RecordingOpponent()


def build_research_bot_class():
    """Create the class lazily so importing datasets/models does not require Sharpy."""

    from dummies.terran.terran_silver_bio import BuildBio
    from sharpy.knowledges import KnowledgeBot
    from sharpy.managers.extensions import BuildDetector, ChatManager
    from sharpy.plans import BuildOrder, IfElse, Step
    from sharpy.plans.acts import (
        ActUnit,
        BuildGas,
        DefensePosition,
        DefensiveBuilding,
        Expand,
        GridBuilding,
        MineOpenBlockedBase,
        Tech,
    )
    from sharpy.plans.acts.terran import BuildAddon, MorphOrbitals, TerranUnit
    from sharpy.plans.tactics import (
        DistributeWorkers,
        PlanFinishEnemy,
    )
    from sharpy.plans.tactics.terran import (
        CallMule,
        ContinueBuilding,
        LowerDepots,
        PlanZoneGatherTerran,
        Repair,
        ScanEnemy,
    )
    from sharpy.plans.tactics.weak import WeakAttack, WeakDefense

    class ControlledTerranBot(KnowledgeBot):
        def __init__(
            self,
            controller: Controller,
            hub: SharedStateHub,
            recorder: TrajectoryRecorder,
            scouting_enabled: bool = True,
        ) -> None:
            super().__init__("Belief Research Terran")
            self.controller = controller
            self.hub = hub
            self.recorder = recorder
            self.scouting_enabled = scouting_enabled
            self.current_macro_action = int(MacroAction.ECONOMY)
            self.previous_macro_action = -1
            self.next_decision_time = float(DECISION_START_SECONDS)
            self.attack = WeakAttack(30)

        def configure_managers(self):
            self.client.game_step = 20
            return [BuildDetector(), ChatManager()]

        async def on_start(self) -> None:
            _apply_retail_api_compatibility(self)
            await super().on_start()
            self.controller.reset()
            self.recorder.metadata["research_start"] = [
                float(self.start_location.x),
                float(self.start_location.y),
            ]
            enemy_start = self.enemy_start_locations[0]
            self.recorder.metadata["opponent_start"] = [
                float(enemy_start.x),
                float(enemy_start.y),
            ]

        async def pre_step_execute(self) -> None:
            own = extract_player_truth(self, TERRAN_UNIT_GROUPS)
            self.hub.publish("research", own)
            observation = legal_observation(self)
            self.recorder.metadata["last_legal_observation"] = observation.tolist()

            opponent = self.hub.latest("opponent")
            if opponent is not None and self.time >= self.next_decision_time:
                privileged = privileged_vector(
                    own,
                    opponent,
                    tuple(self.recorder.metadata["research_start"]),
                    tuple(self.recorder.metadata["opponent_start"]),
                )
                action, policy_info = self.controller.select(
                    observation,
                    privileged,
                    self.previous_macro_action,
                )
                self.current_macro_action = int(action)
                self.recorder.record_decision(
                    observation=observation,
                    legal_api=legal_api_observation(self),
                    privileged=privileged,
                    own=own,
                    opponent=opponent,
                    action=action,
                    previous_action=self.previous_macro_action,
                    policy_info=policy_info,
                )
                self.previous_macro_action = int(action)
                while self.next_decision_time <= self.time:
                    self.next_decision_time += DECISION_INTERVAL_SECONDS

            # PRESSURE controls the shared tactical plumbing, not a separate combat AI.
            self.attack.start_attack_power = (
                12 if self.current_macro_action == int(MacroAction.PRESSURE) else 38
            )

        async def create_plan(self) -> BuildOrder:
            selected = lambda action: (
                lambda ai: ai.current_macro_action == int(action)
            )

            economy = BuildOrder(
                ActUnit(UnitTypeId.SCV, UnitTypeId.COMMANDCENTER, 70),
                Expand(4),
                BuildGas(6),
            )
            production = BuildOrder(
                GridBuilding(UnitTypeId.BARRACKS, 8),
                BuildAddon(UnitTypeId.BARRACKSREACTOR, UnitTypeId.BARRACKS, 5),
                TerranUnit(UnitTypeId.MARINE, 80),
            )
            tech = BuildOrder(
                GridBuilding(UnitTypeId.FACTORY, 2),
                GridBuilding(UnitTypeId.STARPORT, 2),
                BuildAddon(UnitTypeId.FACTORYTECHLAB, UnitTypeId.FACTORY, 1),
                BuildAddon(UnitTypeId.STARPORTREACTOR, UnitTypeId.STARPORT, 1),
                GridBuilding(UnitTypeId.ENGINEERINGBAY, 1),
                Step(None, Tech(UpgradeId.TERRANINFANTRYWEAPONSLEVEL1)),
                TerranUnit(UnitTypeId.SIEGETANK, 8),
                TerranUnit(UnitTypeId.MEDIVAC, 8),
            )
            defense = BuildOrder(
                DefensiveBuilding(
                    UnitTypeId.BUNKER,
                    DefensePosition.Entrance,
                    to_count=2,
                ),
                GridBuilding(UnitTypeId.ENGINEERINGBAY, 1),
                DefensiveBuilding(
                    UnitTypeId.MISSILETURRET,
                    DefensePosition.CenterMineralLine,
                    to_count=1,
                ),
                GridBuilding(UnitTypeId.FACTORY, 1),
                BuildAddon(UnitTypeId.FACTORYTECHLAB, UnitTypeId.FACTORY, 1),
                TerranUnit(UnitTypeId.SIEGETANK, 10),
            )
            scout = BuildOrder(
                Step(None, MorphOrbitals()),
                ScanEnemy(interval_seconds=25),
            )
            macro_choices = BuildOrder(
                IfElse(selected(MacroAction.ECONOMY), economy),
                IfElse(selected(MacroAction.PRODUCTION), production),
                IfElse(selected(MacroAction.TECH), tech),
                IfElse(selected(MacroAction.DEFENSE), defense),
                IfElse(
                    lambda ai: ai.scouting_enabled
                    and ai.current_macro_action == int(MacroAction.SCOUT),
                    scout,
                ),
            )
            tactics = BuildOrder(
                MineOpenBlockedBase(),
                LowerDepots(),
                WeakDefense(),
                CallMule(0),
                DistributeWorkers(),
                Repair(),
                ContinueBuilding(),
                PlanZoneGatherTerran(),
                self.attack,
                PlanFinishEnemy(),
            )
            self.knowledge.data_manager.set_build("controlled_bio")
            return BuildOrder(BuildBio(), macro_choices, tactics)

    return ControlledTerranBot
