from sc2_strategy.features import canonical_unit


def test_canonical_unit_modes() -> None:
    assert canonical_unit("VikingAssault") == "Viking"
    assert canonical_unit("SiegeTankSieged") == "SiegeTank"
    assert canonical_unit("BarracksFlying") == "Barracks"
    assert canonical_unit("RoachBurrowed") == "Roach"
