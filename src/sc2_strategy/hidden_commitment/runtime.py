"""Live bots for the deliberately information-sensitive TvZ benchmark."""

from __future__ import annotations

from typing import Any

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId

from sc2_strategy.belief.features import (
    extract_player_truth,
    legal_api_observation,
    legal_observation,
    privileged_vector,
)
from sc2_strategy.belief.runtime import (
    SharedStateHub,
    TrajectoryRecorder,
    _apply_retail_api_compatibility,
)
from sc2_strategy.belief.schema import TERRAN_UNIT_GROUPS, ZERG_UNIT_GROUPS

from .schema import (
    ATTACK_SECONDS,
    COMMITMENT_SECONDS,
    DECISION_INTERVAL_SECONDS,
    DECISION_START_SECONDS,
    PRODUCTION_END_SECONDS,
    CommitmentBranch,
    CounterAction,
)


def build_hidden_opponent(branch: CommitmentBranch, hub: SharedStateHub):
    """Build one opponent with an identical opener and a seeded hidden branch."""

    from sharpy.knowledges import KnowledgeBot
    from sharpy.plans import BuildOrder, IfElse, Step, StepBuildGas
    from sharpy.plans.acts import ActBuilding, Expand, MineOpenBlockedBase, Tech
    from sharpy.plans.acts.zerg import (
        AutoOverLord,
        MorphLair,
        MorphRavager,
        ZergUnit,
    )
    from sharpy.plans.require import Gas, Supply, Time, UnitExists, UnitReady
    from sharpy.plans.tactics import (
        DistributeWorkers,
        PlanCancelBuilding,
        PlanFinishEnemy,
    )
    from sharpy.plans.tactics.zerg import InjectLarva, SpreadCreep
    from sharpy.plans.tactics.zone_attack import AttackStatus, PlanZoneAttack

    class TimedAllIn(PlanZoneAttack):
        """Hold the common opening, then commit the complete branch army."""

        def __init__(self):
            super().__init__(start_attack_power=9_999)
            self.attack_on_advantage = False

        async def execute(self) -> bool:
            if self.ai.time < ATTACK_SECONDS:
                return True
            self.start_attack_power = 1
            return await super().execute()

        def _should_retreat(self, fight_center, already_attacking):
            return AttackStatus.NotActive

    class HiddenCommitmentOpponent(KnowledgeBot):
        def __init__(self):
            super().__init__(f"Hidden commitment {branch.name}")
            self.benchmark_branch = branch

        def configure_managers(self):
            self.client.game_step = 20
            return super().configure_managers()

        async def on_start(self) -> None:
            _apply_retail_api_compatibility(self)
            await super().on_start()

        async def pre_step_execute(self) -> None:
            await super().pre_step_execute()
            hub.publish("opponent", extract_player_truth(self, ZERG_UNIT_GROUPS))

        async def create_plan(self) -> BuildOrder:
            is_branch = lambda selected: lambda ai: ai.benchmark_branch == selected
            # Every branch shares economy, pool timing, speed, six gases, lair,
            # all three branch-enabling structures, queens, and an eight-ling
            # screen. Only the subsequently produced army identifies the branch.
            shared = BuildOrder(
                ZergUnit(UnitTypeId.DRONE, 46),
                AutoOverLord(),
                Step(Supply(16), Expand(2)),
                Step(
                    UnitExists(UnitTypeId.HATCHERY, 2, include_pending=True),
                    ActBuilding(UnitTypeId.SPAWNINGPOOL, 1),
                ),
                StepBuildGas(1, UnitExists(UnitTypeId.HATCHERY, 2, include_pending=True)),
                StepBuildGas(2, Time(125)),
                StepBuildGas(3, Time(165)),
                StepBuildGas(4, Time(COMMITMENT_SECONDS)),
                StepBuildGas(5, Time(COMMITMENT_SECONDS)),
                StepBuildGas(6, Time(COMMITMENT_SECONDS)),
                Step(
                    UnitReady(UnitTypeId.SPAWNINGPOOL, 1),
                    ZergUnit(UnitTypeId.QUEEN, 4),
                ),
                Step(
                    UnitReady(UnitTypeId.SPAWNINGPOOL, 1),
                    ZergUnit(UnitTypeId.ZERGLING, 8, only_once=True),
                ),
                Step(None, Tech(UpgradeId.ZERGLINGMOVEMENTSPEED), skip_until=Gas(100)),
                Step(Time(145), MorphLair()),
                Step(Time(185), Expand(3)),
                Step(Time(COMMITMENT_SECONDS), Expand(4)),
                Step(Time(COMMITMENT_SECONDS), ActBuilding(UnitTypeId.ROACHWARREN, 1)),
                Step(Time(COMMITMENT_SECONDS), ActBuilding(UnitTypeId.BANELINGNEST, 1)),
                Step(Time(COMMITMENT_SECONDS), ActBuilding(UnitTypeId.SPIRE, 1)),
                Step(Time(COMMITMENT_SECONDS), ActBuilding(UnitTypeId.EVOLUTIONCHAMBER, 2)),
                Step(None, ZergUnit(UnitTypeId.QUEEN, 6)),
            )
            before_attack = lambda ai: ai.time < PRODUCTION_END_SECONDS
            roach_units = BuildOrder(
                Step(
                    UnitReady(UnitTypeId.ROACHWARREN, 1),
                    ZergUnit(UnitTypeId.ROACH, 34, priority=True),
                ),
                Step(UnitReady(UnitTypeId.ROACH, 8), MorphRavager(8), skip_until=Gas(200)),
            )
            roach = BuildOrder(
                IfElse(before_attack, roach_units),
            )
            air_units = Step(
                UnitReady(UnitTypeId.SPIRE, 1),
                ZergUnit(UnitTypeId.MUTALISK, 24, priority=True),
            )
            air = BuildOrder(
                IfElse(before_attack, air_units),
            )
            swarm_units = Step(
                UnitReady(UnitTypeId.BANELINGNEST, 1),
                ZergUnit(UnitTypeId.ZERGLING, 120, priority=True),
            )
            swarm = BuildOrder(
                Step(None, Tech(UpgradeId.ZERGMELEEWEAPONSLEVEL1)),
                Step(None, Tech(UpgradeId.ZERGGROUNDARMORSLEVEL1)),
                IfElse(before_attack, swarm_units),
            )
            branch_plan = BuildOrder(
                IfElse(is_branch(CommitmentBranch.ROACH_RAVAGER), roach),
                IfElse(is_branch(CommitmentBranch.MUTALISK), air),
                IfElse(is_branch(CommitmentBranch.LING_FLOOD), swarm),
            )
            tactics = BuildOrder(
                MineOpenBlockedBase(),
                PlanCancelBuilding(),
                SpreadCreep(),
                InjectLarva(),
                DistributeWorkers(),
                TimedAllIn(),
                Step(None, PlanFinishEnemy(), skip_until=Time(ATTACK_SECONDS)),
            )
            self.knowledge.data_manager.set_build(f"hidden_{branch.name.lower()}")
            return BuildOrder(shared, branch_plan, tactics)

    return HiddenCommitmentOpponent()


def build_counter_bot_class():
    """Build the matched Terran shell used by every benchmark controller."""

    from sharpy.knowledges import KnowledgeBot
    from sharpy.managers.extensions import BuildDetector, ChatManager
    from sharpy.plans import BuildOrder, IfElse, Step, StepBuildGas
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
    from sharpy.plans.acts.terran import (
        AutoDepot,
        BuildAddon,
        MorphOrbitals,
        TerranUnit,
    )
    from sharpy.plans.require import Supply, UnitExists, UnitReady
    from sharpy.plans.tactics import (
        DistributeWorkers,
        PlanFinishEnemy,
        PlanZoneAttack,
        PlanZoneDefense,
    )
    from sharpy.plans.tactics.terran import (
        ContinueBuilding,
        LowerDepots,
        ManTheBunkers,
        PlanZoneGatherTerran,
        Repair,
    )

    class CounterTerranBot(KnowledgeBot):
        def __init__(
            self,
            controller: Any,
            hub: SharedStateHub,
            recorder: TrajectoryRecorder,
        ) -> None:
            super().__init__("Hidden Commitment Counter Terran")
            self.controller = controller
            self.hub = hub
            self.recorder = recorder
            self.current_macro_action = int(CounterAction.SCOUT)
            self.previous_macro_action = -1
            self.locked_doctrine: CounterAction | None = None
            self.next_decision_time = float(DECISION_START_SECONDS)
            self.attack = PlanZoneAttack(9_999)
            self.legal_trace: list[list[float]] = []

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
            self.legal_trace.append(observation.tolist())
            observe = getattr(self.controller, "observe", None)
            if observe is not None:
                observe(observation, self.previous_macro_action)
            opponent = self.hub.latest("opponent")
            if opponent is not None and self.time >= self.next_decision_time:
                privileged = privileged_vector(
                    own,
                    opponent,
                    tuple(self.recorder.metadata["research_start"]),
                    tuple(self.recorder.metadata["opponent_start"]),
                )
                requested, policy_info = self.controller.select(
                    observation, privileged, self.previous_macro_action
                )
                requested = CounterAction(int(requested))
                if requested == CounterAction.SCOUT and self.locked_doctrine is None:
                    # SCOUT is an auditable two-sweep information action over the
                    # legally known enemy main and natural. It is issued after this
                    # decision observation, so only subsequent observations contain
                    # the short reveal.
                    targets = sorted(
                        self.expansion_locations_list,
                        key=lambda point: point.distance_to(self.enemy_start_locations[0]),
                    )[:2]
                    orbitals = self.structures(UnitTypeId.ORBITALCOMMAND).ready.filter(
                        lambda unit: unit.energy >= 50
                    )
                    for orbital, target in zip(orbitals, targets, strict=False):
                        orbital(AbilityId.SCANNERSWEEP_SCAN, target)
                if self.locked_doctrine is None and requested != CounterAction.SCOUT:
                    self.locked_doctrine = requested
                action = (
                    self.locked_doctrine
                    if self.locked_doctrine is not None
                    else CounterAction.SCOUT
                )
                policy_info = {
                    **policy_info,
                    "requested_action": requested.name.lower(),
                    "executed_macro_action": action.name.lower(),
                    "locked_doctrine": (
                        self.locked_doctrine.name.lower()
                        if self.locked_doctrine is not None
                        else None
                    ),
                }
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
                # Preserve every legal observation, including short scan windows
                # that can expire between 20-second macro decisions. This trace is
                # the recurrent controller's legal training input, not privileged
                # state.
                assert self.recorder.pending is not None
                self.recorder.pending["legal_history_to_decision"] = self.legal_trace
                self.legal_trace = []
                self.previous_macro_action = int(action)
                while self.next_decision_time <= self.time:
                    self.next_decision_time += DECISION_INTERVAL_SECONDS
            # Once the committed wave is defended, finish decisively. Waiting for
            # a large power threshold left successful anti-swarm defenses as cap
            # ties despite a surviving counter-army.
            self.attack.start_attack_power = 1 if self.time >= 620 else 9_999

        async def create_plan(self) -> BuildOrder:
            selected = lambda doctrine: lambda ai: ai.locked_doctrine == doctrine
            common = BuildOrder(
                Step(
                    None,
                    ActUnit(UnitTypeId.SCV, UnitTypeId.COMMANDCENTER, 19),
                    skip=UnitExists(UnitTypeId.ORBITALCOMMAND, 1),
                ),
                Step(Supply(13), GridBuilding(UnitTypeId.SUPPLYDEPOT, 1, priority=True)),
                GridBuilding(UnitTypeId.BARRACKS, 1, priority=True),
                StepBuildGas(1, Supply(15)),
                Step(None, MorphOrbitals(), skip_until=UnitReady(UnitTypeId.BARRACKS, 1)),
                Step(
                    UnitReady(UnitTypeId.ORBITALCOMMAND, 1),
                    ActUnit(UnitTypeId.SCV, UnitTypeId.COMMANDCENTER, 50),
                ),
                Step(UnitReady(UnitTypeId.BARRACKS, 1), TerranUnit(UnitTypeId.MARINE, 6)),
                Step(UnitExists(UnitTypeId.BARRACKS, 1), Expand(2)),
                GridBuilding(UnitTypeId.SUPPLYDEPOT, 2, priority=True),
                GridBuilding(UnitTypeId.FACTORY, 2),
                BuildGas(2),
                GridBuilding(UnitTypeId.BARRACKS, 2),
                AutoDepot(),
            )
            anti_armor = BuildOrder(
                GridBuilding(UnitTypeId.BARRACKS, 6),
                BuildAddon(UnitTypeId.BARRACKSTECHLAB, UnitTypeId.BARRACKS, 5),
                TerranUnit(UnitTypeId.MARAUDER, 45, priority=True),
                Step(None, Tech(UpgradeId.PUNISHERGRENADES)),
                DefensiveBuilding(UnitTypeId.BUNKER, DefensePosition.Entrance, 2),
            )
            anti_air = BuildOrder(
                GridBuilding(UnitTypeId.ENGINEERINGBAY, 1),
                GridBuilding(UnitTypeId.ARMORY, 1),
                BuildGas(6),
                BuildAddon(UnitTypeId.FACTORYTECHLAB, UnitTypeId.FACTORY, 2),
                TerranUnit(UnitTypeId.THOR, 6, priority=True),
                GridBuilding(UnitTypeId.STARPORT, 5),
                TerranUnit(UnitTypeId.VIKINGFIGHTER, 14),
                GridBuilding(UnitTypeId.MISSILETURRET, 6),
            )
            anti_swarm = BuildOrder(
                GridBuilding(UnitTypeId.ARMORY, 1),
                GridBuilding(UnitTypeId.FACTORY, 3),
                TerranUnit(UnitTypeId.HELLIONTANK, 24, priority=True),
                TerranUnit(UnitTypeId.HELLION, 8),
                TerranUnit(UnitTypeId.WIDOWMINE, 10, priority=True),
                GridBuilding(UnitTypeId.BUNKER, 5),
            )
            choices = BuildOrder(
                IfElse(selected(CounterAction.ANTI_ARMOR), anti_armor),
                IfElse(selected(CounterAction.ANTI_AIR), anti_air),
                IfElse(selected(CounterAction.ANTI_SWARM), anti_swarm),
            )
            tactics = BuildOrder(
                MineOpenBlockedBase(),
                LowerDepots(),
                PlanZoneDefense(),
                DistributeWorkers(),
                ManTheBunkers(),
                Repair(),
                ContinueBuilding(),
                PlanZoneGatherTerran(),
                self.attack,
                PlanFinishEnemy(),
            )
            self.knowledge.data_manager.set_build("hidden_commitment_counter")
            return BuildOrder(common, choices, tactics)

    return CounterTerranBot
