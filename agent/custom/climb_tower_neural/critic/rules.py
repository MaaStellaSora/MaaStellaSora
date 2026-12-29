"""Rules shared by the live tower readers and model adapters."""
from .vendor.stella_sim import ROUTE


BATTLE_ROUTE = tuple(floor for kind, floor, _ in ROUTE if kind == "BATTLE")
SHOP_FLOORS = tuple(floor for kind, floor, _ in ROUTE if kind == "SHOP")

# The frozen simulator enforces these limits internally.
MAX_POTENTIAL_LEVEL = 6
MAX_SHOP_RESTOCKS = 2
SHOP_SLOTS = 8


def shared_enhancement_bonus(levels):
    """Only matching gains on uncapped cards identify a page-wide bonus."""
    deltas = {new - old for old, new in levels if old < MAX_POTENTIAL_LEVEL - 1}
    if deltas == {1}:
        return False
    if deltas == {2}:
        return True
    return None
