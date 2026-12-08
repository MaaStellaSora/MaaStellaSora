"""Frozen public mechanics and forced continuation for live potential inference.

Event lookahead samples only the route to the next visible decision. Integer
random draws and exact Fraction posteriors preserve the shipped seed stream.
Full-action replay and snapshot assertions live in the regression fixtures.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, fields, is_dataclass, replace
from fractions import Fraction
from functools import lru_cache
from math import gcd
from random import Random
from typing import Any, Iterable

F = Fraction
ONE = F(1)
ZERO = F(0)
MODEL_VERSION = "state_space_v6_20261115_r4"
INITIAL_POOL_LENGTHS = (3, 9, 3, 9, 3, 9)
PRICES = (60, 120, 180, 260, 340, 540, 740)
DRINK_PRICES = (100, 160, 200)
EMPTY_STOCK = ((0, 0, 0), (0, 0, 0))
FORCED_PHASES = frozenset(("ADVANCE", "CORE", "DRAW", "EVENT_DRAW", "SHOP_UNSEEN"))


class ModelGap(RuntimeError):
    def __init__(self, reason: str, details: Any = None):
        self.reason = reason
        self.details = details
        super().__init__(reason if details is None else f"{reason}: {details}")


class InvalidState(ValueError):
    def __init__(self, reason: str, details: Any = None):
        self.reason = reason
        self.details = details
        super().__init__(reason if details is None else f"{reason}: {details}")


@dataclass(frozen=True, slots=True)
class Source:
    rarity: str = "regular"
    roleMode: str = "any"
    boundRole: int = 0
    returnPhase: str = "ADVANCE"
    rerollAllowed: bool = True


@dataclass(frozen=True, slots=True)
class Action:
    kind: str
    index: int = 0
    price: int = 0
    type: int = 0
    key: str = ""


FORCED_ACTIONS = {
    "ADVANCE": Action("ADVANCE"), "CORE": Action("CONFIRM_CORE"),
    "DRAW": Action("GENERATE_PAGE"), "EVENT_DRAW": Action("GENERATE_EVENT"),
    "SHOP_UNSEEN": Action("OPEN_SHOP"),
}


@dataclass(frozen=True, slots=True)
class PublicState:
    model: str = MODEL_VERSION
    phase: str = "ADVANCE"
    node: int = 1                         # next route instruction, ONE based
    floor: int = 0
    H: tuple = ()                         # role,quality,target,level,count
    # These two fields are intentionally REQUIRED. PublicState() must not
    # silently choose a particular preset or invent the missing catalogue.
    pools: tuple = field(kw_only=True)
    cap: int = field(kw_only=True)
    P: bool = False
    Q: bool = False
    h: int = 0
    eBel: tuple = ((0, 0, ONE),)
    cBel: tuple = ((0, 0, ONE),)
    coins: int = 400
    freeEnhance: bool = True
    paidIndex: int = 0
    stock: tuple = EMPTY_STOCK
    restocks: int = 2
    firstInitial: bool = False
    shopReturnPhase: str = "ADVANCE"
    shopOrdinal: int = 0
    offer: tuple = ()                     # new,role,q,target,old,new,index(1)
    source: Source | None = None
    k: int = 0
    seen: tuple = ()
    eventId: int = 0
    eventOptions: tuple = ()


@dataclass(frozen=True, slots=True)
class CoinLatent:
    gC: int = 0
    fC: int = 0


ROUTE = (
    ("BATTLE",1,80),("CORE",1,0),("EXTRA",1,0),("EVENT",2,0),
    ("BATTLE",3,80),("DRAW",3,0),("EXTRA",3,0),
    ("BATTLE",4,320),("DRAW",4,0),("SHOP",5,1),
    ("BATTLE",6,700),("CORE",6,0),("DRAW",6,0),
    ("BATTLE",7,80),("BATTLE",8,320),("CORE",8,0),("DRAW",8,0),
    ("EVENT",9,0),("BATTLE",10,80),("CORE",10,0),("EXTRA",10,0),
    ("BATTLE",11,320),("DRAW",11,0),("DRAW",11,0),("SHOP",12,2),
    ("BATTLE",13,700),("CORE",13,0),("DRAW",13,0),
    ("BATTLE",14,80),("EXTRA",14,0),
    ("BATTLE",15,320),("CORE",15,0),("DRAW",15,0),("EVENT",16,0),
    ("BATTLE",17,80),("DRAW",17,0),("EXTRA",17,0),
    ("BATTLE",18,320),("DRAW",18,0),("DRAW",18,0),("SHOP",19,3),
    ("BATTLE",20,700),("DRAW",20,0),("DRAW",20,0),("SHOP",20,4),
)

# Section 10.2 of state_space_v6_20261115_r4; integer exact outcome kernels.
# id -> (ordinary weight, predictive IDs, {option:(cost,outcomes)})
# outcome = (numerator,denominator,net_coin_delta,rarity,role_scope)
EVENT_DATA: dict = {101: (10,
       (10101, 10102, 10103, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10101: (100, ((1, 1, -100, 'common', 'party'),)),
        10102: (120, ((1, 1, -120, 'regular', 'party'),)),
        10103: (0, ((1, 1, 30, 'none', 'none'),))}),
 102: (6,
       (10201, 10202, 10203, 10204, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10201: (120, ((1, 1, -120, 'regular', 'support_random'),)),
        10202: (160, ((1, 1, -160, 'regular', 'main'),)),
        10203: (200, ((1, 1, -200, 'rare', 'party'),)),
        10204: (0, ((1, 1, 30, 'none', 'none'),))}),
 103: (60,
       (10301, 10302, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10301: (0, ((1, 1, 150, 'none', 'none'),)),
        10302: (0, ((1, 1, 30, 'none', 'none'),))}),
 104: (4,
       (10401, 10402, 10403, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10401: (0, ((1, 1, 0, 'rare', 'party'),)),
        10402: (200, ((1, 1, -200, 'rare', 'party'),)),
        10403: (0, ((1, 1, 30, 'none', 'none'),))}),
 105: (0,
       (10501, 10502, 10503, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10501: (0, ((1, 2, 200, 'none', 'none'), (1, 2, -100, 'none', 'none'))),
        10502: (0, ((200, 389, 650, 'none', 'none'), (189, 389, -200, 'none', 'none'))),
        10503: (0, ((1, 1, 30, 'none', 'none'),))}),
 106: (4,
       (10601, 10602, 10603, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10601: (0, ((1, 2, 0, 'rare', 'party'), (1, 2, 0, 'none', 'none'))),
        10602: (0, ((1, 1, 0, 'common', 'party'),)),
        10603: (0, ((1, 1, 30, 'none', 'none'),))}),
 107: (40,
       (0,),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10701: (0, ((1, 1, 0, 'none', 'none'),)),
        10702: (0, ((1, 1, 0, 'none', 'none'),)),
        10703: (0, ((1, 1, 0, 'none', 'none'),)),
        10704: (0, ((1, 1, 0, 'none', 'none'),)),
        10705: (0, ((1, 1, 0, 'none', 'none'),)),
        10706: (0, ((1, 1, 0, 'none', 'none'),)),
        10707: (0, ((1, 1, 0, 'none', 'none'),)),
        10708: (0, ((1, 1, 0, 'none', 'none'),))}),
 108: (20,
       (10809, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10801: (140, ((1, 1, -140, 'none', 'none'),)),
        10802: (140, ((1, 1, -140, 'none', 'none'),)),
        10803: (140, ((1, 1, -140, 'none', 'none'),)),
        10804: (140, ((1, 1, -140, 'none', 'none'),)),
        10805: (140, ((1, 1, -140, 'none', 'none'),)),
        10806: (140, ((1, 1, -140, 'none', 'none'),)),
        10807: (140, ((1, 1, -140, 'none', 'none'),)),
        10808: (90, ((1, 1, -90, 'none', 'none'),)),
        10809: (0, ((1, 1, 30, 'none', 'none'),))}),
 109: (8,
       (10901, 10902, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        10901: (0, ((1, 2, 100, 'none', 'none'), (1, 2, 0, 'common', 'party'))),
        10902: (120, ((1, 1, -120, 'regular', 'party'),))}),
 110: (4,
       (11001, 11002, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11001: (0, ((1, 2, 120, 'none', 'none'), (1, 2, 0, 'rare', 'party'))),
        11002: (160, ((1, 1, -160, 'rare', 'party'),))}),
 111: (8,
       (11101, 11102, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11101: (0, ((1, 1, 0, 'none', 'none'),)),
        11102: (0, ((1, 1, 0, 'common', 'party'),))}),
 112: (8,
       (11201, 11202, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11201: (0, ((1, 1, 0, 'none', 'none'),)),
        11202: (0, ((1, 1, 0, 'regular', 'party'),))}),
 113: (3,
       (11301, 11302, 11303, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11301: (0, ((1, 1, 0, 'none', 'none'),)),
        11302: (0, ((1, 1, 0, 'regular', 'party'),)),
        11303: (0, ((1, 1, 0, 'rare', 'party'),))}),
 114: (20,
       (11403, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11401: (0, ((1, 1, 0, 'none', 'none'),)),
        11402: (0, ((1, 1, 0, 'none', 'none'),)),
        11403: (0, ((1, 1, 0, 'none', 'none'),)),
        11404: (0, ((1, 1, 0, 'none', 'none'),)),
        11405: (0, ((1, 1, 0, 'none', 'none'),))}),
 115: (10,
       (11503, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11501: (0, ((1, 1, 0, 'none', 'none'),)),
        11502: (0, ((1, 1, 0, 'none', 'none'),)),
        11503: (0, ((1, 1, 0, 'regular', 'party'),)),
        11504: (0, ((1, 1, 0, 'none', 'none'),)),
        11505: (0, ((1, 1, 0, 'none', 'none'),))}),
 116: (3,
       (11603, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11601: (0, ((1, 1, 0, 'none', 'none'),)),
        11602: (0, ((1, 1, 0, 'none', 'none'),)),
        11603: (0, ((1, 1, 0, 'rare', 'party'),)),
        11604: (0, ((1, 1, 0, 'none', 'none'),)),
        11605: (0, ((1, 1, 0, 'none', 'none'),))}),
 117: (60,
       (11701, 11702, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11701: (0, ((1, 4, 100, 'none', 'none'), (1, 4, -100, 'none', 'none'), (1, 2, 0, 'none', 'none'))),
        11702: (0, ((1, 1, 30, 'none', 'none'),))}),
 118: (8,
       (11801, 11802, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11801: (0,
                ((1, 3, 100, 'none', 'none'),
                 (1, 3, -100, 'none', 'none'),
                 (1, 6, 0, 'none', 'none'),
                 (1, 6, 0, 'regular', 'party'))),
        11802: (0, ((1, 1, 30, 'none', 'none'),))}),
 119: (3,
       (11901, 11902, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        11901: (0, ((1, 3, 120, 'none', 'none'), (1, 3, -120, 'none', 'none'), (1, 3, 0, 'rare', 'party'))),
        11902: (0, ((1, 1, 30, 'none', 'none'),))}),
 120: (20,
       (12001, 12002, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12001: (50, ((1, 1, -50, 'none', 'none'),)),
        12002: (0, ((1, 1, 0, 'none', 'none'),))}),
 121: (8,
       (12101, 12102, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12101: (100, ((1, 1, -100, 'regular', 'party'),)),
        12102: (0, ((1, 2, 0, 'none', 'none'), (1, 2, 0, 'regular', 'party')))}),
 122: (3,
       (12201, 12202, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12201: (180, ((1, 1, -180, 'rare', 'party'),)),
        12202: (0, ((1, 2, 0, 'none', 'none'), (1, 2, 0, 'rare', 'party')))}),
 123: (8,
       (12301, 12302, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12301: (50, ((1, 1, -50, 'none', 'none'),)),
        12302: (0, ((1, 1, 0, 'regular', 'party'),))}),
 124: (8,
       (12401, 12402, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12401: (0, ((1, 3, 0, 'regular', 'party'), (2, 3, 0, 'none', 'none'))),
        12402: (0, ((1, 1, 30, 'none', 'none'),))}),
 125: (4,
       (12501, 12502, 12503, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12501: (0, ((1, 3, 0, 'common', 'party'), (2, 3, 0, 'none', 'none'))),
        12502: (0, ((1, 3, 0, 'rare', 'party'), (2, 3, 0, 'none', 'none'))),
        12503: (0, ((1, 1, 30, 'none', 'none'),))}),
 126: (8,
       (12601, 12602, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12601: (0, ((1, 1, 0, 'common', 'support_random'),)),
        12602: (0, ((1, 1, 0, 'none', 'none'),))}),
 127: (40,
       (12701, 12702, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12701: (0, ((1, 1, 0, 'regular', 'support_random'),)),
        12702: (0, ((1, 1, 0, 'none', 'none'),))}),
 128: (4,
       (12801, 12802, 0),
       {0: (0, ((1, 1, 0, 'none', 'none'),)),
        12801: (0, ((1, 1, 0, 'rare', 'support_random'),)),
        12802: (0, ((1, 1, 30, 'none', 'none'),))})}

# Safe action reductions retained from the original optimized solver.
DOMINANCE = {
 101:((10103,0),),102:((10204,0),),103:((10301,0),(10301,10302)),
 104:((10403,0),(10401,10402)),105:((10503,0),),106:((10603,0),),
 108:((10809,0),),111:((11101,0),),112:((11201,0),),113:((11301,0),),
 114:((11403,0),),117:((11702,0),),118:((11802,0),),119:((11902,0),),
 120:((12002,0),),124:((12402,0),),125:((12503,0),),
 126:((12602,0),),127:((12702,0),),128:((12802,0),),
}


def score(s: PublicState) -> int:
    return _inventory_score(s.H)


@lru_cache(maxsize=8192)
def _inventory_score(inventory) -> int:
    return sum(min(t, level) * n for _, _, t, level, n in inventory)


def action_key(a: Action) -> str:
    if a.kind == "SELECT":
        return a.key
    if a.kind == "REROLL":
        return "02_REROLL"
    if a.kind == "ENHANCE":
        return "03_FREE_ENHANCE" if a.price == 0 else f"04_PAID_ENHANCE_{a.price:04d}"
    if a.kind == "BUY":
        return f"05_BUY_{a.type:02d}_{a.price:04d}"
    if a.kind == "RESTOCK":
        return "06_RESTOCK"
    if a.kind == "EVENT_OPTION":
        return f"07_EVENT_{a.type:03d}_{a.index:06d}"
    if a.kind == "CONTINUE":
        return "08_01_CONTINUE"
    if a.kind == "LEAVE":
        return "08_02_LEAVE"
    if a.kind == "SKIP_EVENT":
        return "08_03_SKIP_EVENT"
    return f"09_FORCED_{a.kind}_{a.type:02d}_{a.price:04d}_{a.index:06d}"


def legal_actions(s: PublicState) -> tuple[Action, ...]:
    out: list[Action] = []
    if s.phase in ("PAGE", "ENHANCE_PAGE"):
        seen = set()
        for i, c in enumerate(s.offer, 1):
            if c[0] == 0:
                semantic = ("O", c[1:6])
                key = "01_SELECT_0_" + "".join(f"{x:02d}_" for x in c[1:6])
            else:
                pi = 2*(c[1]-1) + c[2]-1
                pool = list(s.pools[pi]); j = c[6]-1
                if not 0 <= j < len(pool) or pool[j] != c[3]:
                    raise InvalidState("new offer does not match its post-display pool")
                pool[j] = pool[-1]; pool.pop()
                semantic = ("N", c[1], c[2], c[3], c[5], tuple(pool))
                key = "01_SELECT_1_" + "".join(f"{x:02d}_" for x in (c[1],c[2],c[6],c[3],c[5]))
            if semantic not in seen:
                seen.add(semantic); out.append(Action("SELECT", i, key=key))
        if s.phase == "PAGE" and s.coins >= 40 and (s.source is None or s.source.rerollAllowed):
            out.append(Action("REROLL", price=40))
    elif s.phase == "SHOP":
        for t in range(2):
            j = next((j for j, n in enumerate(s.stock[t]) if n > 0), None)
            if j is not None and s.coins >= DRINK_PRICES[j]:
                out.append(Action("BUY", j+1, DRINK_PRICES[j], t+1))
        if any(row[3] < 6 for row in s.H):
            cost = 0 if s.freeEnhance else PRICES[min(s.paidIndex, 6)]
            if cost == 0 or s.coins >= cost:
                out.append(Action("ENHANCE", price=cost))
        if s.restocks > 0 and s.coins >= 100:
            out.append(Action("RESTOCK", price=100))
        out.append(Action("LEAVE"))
    elif s.phase == "EVENT":
        if s.eventId not in EVENT_DATA:
            raise ModelGap("UNKNOWN_EVENT", s.eventId)
        _, predictive, opts = EVENT_DATA[s.eventId]
        for oid in predictive:
            if oid not in s.eventOptions:
                continue
            cost, _ = opts[oid]
            if cost == 0 or s.coins >= cost:
                out.append(Action("SKIP_EVENT", type=s.eventId) if oid == 0
                           else Action("EVENT_OPTION", oid, cost, s.eventId))
        ids = {a.index for a in out}
        removed = {b for a, b in DOMINANCE.get(s.eventId, ()) if a in ids}
        out = [a for a in out if a.index not in removed]
        if not out:
            raise ModelGap("NO_MODELED_VISIBLE_EVENT_ACTION", s.eventId)
    elif s.phase == "END":
        pass
    else:
        if s.phase not in FORCED_ACTIONS:
            raise ModelGap("UNKNOWN_PHASE", s.phase)
        out.append(FORCED_ACTIONS[s.phase])
    return tuple(sorted(out, key=action_key))


def _bern(rng: Random, num: int, den: int) -> bool:
    return num >= den or (num > 0 and rng.randrange(den) < num)


def _weighted_int(rng: Random, weights: Iterable[int]) -> int:
    w = tuple(weights); total = sum(w)
    if total <= 0:
        raise InvalidState("nonpositive categorical total")
    x = rng.randrange(total)
    for i, a in enumerate(w):
        if x < a:
            return i
        x -= a
    raise AssertionError("unreachable categorical tail")


@lru_cache(maxsize=20000)
def _fraction_weights(probabilities: tuple[Fraction, ...]) -> tuple[int, ...]:
    den = 1
    for p in probabilities:
        if p < 0:
            raise InvalidState("negative probability")
        den = den * p.denominator // gcd(den, p.denominator)
    if sum(probabilities, ZERO) != ONE:
        raise InvalidState("probability mass must sum exactly to one")
    return tuple(p.numerator * (den // p.denominator) for p in probabilities)


def _weighted_fraction(rng: Random, probabilities: tuple[Fraction, ...]) -> int:
    return _weighted_int(rng, _fraction_weights(probabilities))


def sample_latent(s: PublicState, rng: Random) -> CoinLatent:
    # Keep the frozen sampler's enhancement draw so event seeds retain their coin/page stream.
    _weighted_fraction(rng, tuple(row[2] for row in s.eBel))
    c = s.cBel[_weighted_fraction(rng, tuple(row[2] for row in s.cBel))]
    return CoinLatent(c[0], c[1])


def _hist_change(H: tuple, cat: tuple, delta: int) -> tuple:
    d = {tuple(row[:4]): row[4] for row in H}
    n = d.get(cat, 0) + delta
    if n < 0:
        raise InvalidState("negative learned category count")
    if n:
        d[cat] = n
    else:
        d.pop(cat, None)
    return tuple((*c, n) for c, n in sorted(d.items()))


def _uniform_old(H: tuple, k: int, rng: Random) -> tuple:
    expanded = [row[:4] for row in H for _ in range(row[4])]
    if k > len(expanded):
        raise ModelGap("OLD_POOL_EXHAUSTED", (k, len(expanded)))
    picked = sorted(rng.sample(expanded, k)) if k else []
    return tuple((0, *row, row[3]+1, 0) for row in picked)


def _new_draw(pool: tuple, k: int, rng: Random) -> tuple[tuple, tuple]:
    if k < 0 or k > len(pool):
        raise ModelGap("NEW_POOL_EXHAUSTED", (k, len(pool)))
    a = list(pool)
    if 0 < k < len(a):
        for j in range(k):
            v = rng.randrange(j, len(a)); a[j], a[v] = a[v], a[j]
    return tuple(a), tuple(a[:k])


def _quality_count(k: int, nr: int, nc: int, rarity: str, rng: Random) -> int:
    if k > nr + nc:
        raise ModelGap("QUALITY_SUBPOOL_EXHAUSTED", (k, nr, nc))
    if rarity == "rare":
        raw = k
    elif rarity == "common":
        raw = 0
    elif rarity == "regular":
        raw = sum(_bern(rng, 1, 5) for _ in range(k))
    else:
        raise InvalidState("unknown rarity")
    return min(min(k, nr), max(max(0, k-nc), raw))


def ordinary_old_probability(count: int, role: int) -> Fraction:
    """Section 5.2. Count includes target-zero and already-full IDs."""
    tau = 6 if role == 1 else 5
    return ZERO if count <= 1 else F(1,2) if count <= 3 else F(3,4) if count < tau else ONE


def _regular_page(s: PublicState, rng: Random) -> PublicState:
    src = s.source
    if src is None:
        raise InvalidState("potential source missing")
    if src.roleMode == "main":
        role = 1
    elif src.roleMode == "bound":
        role = src.boundRole
    elif src.roleMode == "any":
        weights = []
        for role in (1, 2, 3):
            c = sum(row[4] for row in s.H if row[0] == role)
            tau = 6 if role == 1 else 5
            w = max(1, min(100, 30*min(4, max(0, tau-c))-10))
            weights.append((4 if role == 1 else 3)*w)
        role = _weighted_int(rng, weights)+1
    else:
        raise InvalidState("unknown role source")
    owned = tuple(row for row in s.H if row[0] == role)
    eligible = tuple(row for row in owned if row[3] < 6)
    c, u = sum(r[4] for r in owned), sum(r[4] for r in eligible)
    if c-u >= 10:
        raise ModelGap("NEW_POOL_EXHAUSTED", {"role":role,"actual_full_count":c-u})
    q = ordinary_old_probability(c, role)
    qn, qd = q.numerator, q.denominator
    old_n = min(u, sum(_bern(rng, qn, qd) for _ in range(3)))
    new_n = 3-old_n
    nr, nc = s.pools[2*role-2], s.pools[2*role-1]
    old_r = tuple(row for row in eligible if row[1] == 1)
    old_c = tuple(row for row in eligible if row[1] == 2)
    kr = _quality_count(new_n, len(nr), len(nc), src.rarity, rng)
    ko = _quality_count(old_n, sum(r[4] for r in old_r), sum(r[4] for r in old_c), src.rarity, rng)
    pr, cr = _new_draw(nr, kr, rng)
    pc, cc = _new_draw(nc, new_n-kr, rng)
    pools = list(s.pools); pools[2*role-2] = pr; pools[2*role-1] = pc
    prefix = [(1, role, 1, target, 0, 0, j) for j, target in enumerate(cr, 1)]
    prefix += [(1, role, 2, target, 0, 0, j) for j, target in enumerate(cc, 1)]
    P, Q = s.P, s.Q
    offer = []
    for row in prefix:
        if not P and _bern(rng, 49, 100):
            grade = 1; P = True
        elif s.h >= 10:
            grade = 2; P = False; Q = False
        elif Q:
            grade = 3; P = False; Q = False
        elif _bern(rng, 1, 3):
            grade = 2; P = False; Q = True
        else:
            grade = 3; P = False; Q = False
        offer.append((*row[:5], grade, row[6]))
    if s.h >= 10:
        Q = False
    offer.extend(_uniform_old(old_r, ko, rng))
    offer.extend(_uniform_old(old_c, old_n-ko, rng))
    return replace(s, phase="PAGE", pools=tuple(pools), offer=tuple(offer), P=P, Q=Q)


def _select(s: PublicState, index: int) -> PublicState:
    if not 1 <= index <= len(s.offer) or s.source is None:
        raise InvalidState("invalid selection")
    c = s.offer[index-1]
    pools = s.pools; h = s.h; Q = s.Q
    if c[0]:
        pi = 2*(c[1]-1)+c[2]-1
        p = list(pools[pi]); j = c[6]-1
        if not 0 <= j < len(p) or p[j] != c[3]:
            raise InvalidState("new candidate mismatch")
        p[j] = p[-1]; p.pop()
        pp = list(pools); pp[pi] = tuple(p); pools = tuple(pp)
        H = _hist_change(s.H, (c[1], c[2], c[3], c[5]), 1)
        if c[5] == 3:
            h += 1
        if h >= 10:
            Q = False
    else:
        H = _hist_change(s.H, (c[1],c[2],c[3],c[4]), -1)
        H = _hist_change(H, (c[1],c[2],c[3],c[5]), 1)
    return replace(s, H=H, pools=pools, h=h, Q=Q, phase=s.source.returnPhase, source=None, offer=())


def _enhance_prob(g: int, f: int) -> Fraction:
    return ZERO if g >= 5 else F(min(3*(f+1), 10), 10)


def _enhance_latent(g: int, f: int, bonus: bool) -> tuple[int, int]:
    ng, nf = (g+1, 0) if bonus else (g, min(f+1, 3))
    return (5, 0) if ng >= 5 else (ng, nf)


@lru_cache(maxsize=20000)
def _enhance_posterior(belief: tuple, observed_bonus: bool | None) -> tuple:
    mass = defaultdict(F)
    for g, f, prior in belief:
        p = _enhance_prob(g, f)
        for b, q in ((False, ONE-p), (True, p)):
            if q and (observed_bonus is None or b == observed_bonus):
                mass[_enhance_latent(g, f, b)] += prior*q
    total = sum(mass.values(), ZERO)
    if total <= 0:
        raise InvalidState("impossible enhancement observation")
    return tuple((g, f, p/total) for (g, f), p in sorted(mass.items()))


def _shelf(s: PublicState, rng: Random, *, initial: bool = False) -> PublicState:
    u, _ = rng.sample(range(10), 2)
    y = int(u < 6)
    x = min(2, sum(_bern(rng, 65-5*y, 100) for _ in range(4)))
    b = int(s.shopOrdinal == 1)
    ng, nm = 2-b+x, b+y
    middle_initial = initial and s.shopOrdinal in (2, 3)
    half_n = min(2, sum(_bern(rng, 3 if middle_initial else 7, 4 if middle_initial else 10) for _ in range(3)))
    discounted = rng.sample(range(8), 4)
    half = frozenset(rng.sample(discounted, half_n))
    discount_set = frozenset(discounted)
    stock = [[0,0,0],[0,0,0]]
    for i in range(ng+nm):
        role = 0 if i < ng else 1
        price = 0 if i in half else 1 if i in discount_set else 2
        stock[role][price] += 1
    return replace(s, stock=tuple(map(tuple, stock)), phase="SHOP", firstInitial=False, offer=(), source=None)


# Exact observation grouping at each automatic route boundary.
# Descriptor: next node, last floor, battles since extra NPC, phase, coin delta, shop.
@lru_cache(maxsize=30000)
def _coin_paths(node: int, k: int, g: int, f: int) -> tuple:
    paths = [(ONE, node, k, g, f, 0)]
    result = defaultdict(F)
    while paths:
        p,pos,kk,gg,ff,money = paths.pop()
        if pos > len(ROUTE):
            result[((pos,20,kk,"END",money,0),gg,ff)] += p
            continue
        kind,floor,arg = ROUTE[pos-1]; pos += 1
        if kind == "BATTLE":
            kk = min(4,kk+1)
            pb = ZERO if gg >= 5 else F(min(30*(ff+1),100),101)
            if pb:
                paths.append((p*pb,pos,kk,gg+1,0,money+arg+50))
            if pb < ONE:
                nf=0 if gg>=5 else min(3,ff+1)
                paths.append((p*(ONE-pb),pos,kk,gg,nf,money+arg))
        elif kind == "EXTRA":
            pe = F(min(30*kk,100),101)
            if pe:
                result[((pos,floor,0,"EVENT_DRAW",money,0),gg,ff)] += p*pe
            if pe < ONE:
                paths.append((p*(ONE-pe),pos,kk,gg,ff,money))
        else:
            phase={"CORE":"CORE","DRAW":"DRAW","EVENT":"EVENT_DRAW","SHOP":"SHOP_UNSEEN"}[kind]
            result[((pos,floor,kk,phase,money,arg if kind=="SHOP" else 0),gg,ff)] += p
    return tuple((p,desc,(gg,ff)) for (desc,gg,ff),p in sorted(result.items()))


@lru_cache(maxsize=40000)
def _coin_belief_outputs(node: int, k: int, belief: tuple) -> dict:
    groups=defaultdict(lambda: defaultdict(F))
    for g,f,prior in belief:
        for p,desc,nxt in _coin_paths(node,k,g,f):
            groups[desc][nxt] += prior*p
    out={}
    for desc,masses in groups.items():
        total=sum(masses.values(),ZERO)
        out[desc]=tuple((*latent,p/total) for latent,p in sorted(masses.items()))
    return out


def _advance(s: PublicState, rng: Random, latent: CoinLatent) -> tuple[PublicState,CoinLatent]:
    paths=_coin_paths(s.node,s.k,latent.gC,latent.fC)
    _,desc,nxt=paths[_weighted_fraction(rng,tuple(row[0] for row in paths))]
    belief=_coin_belief_outputs(s.node,s.k,s.cBel).get(desc)
    if belief is None:
        raise InvalidState("latent coin particle inconsistent with public belief")
    node,floor,k,phase,delta,shop=desc
    kw=dict(node=node,floor=floor,k=k,phase=phase,coins=s.coins+delta,cBel=belief)
    if phase=="DRAW":kw["source"]=Source()
    elif phase=="SHOP_UNSEEN":
        kw.update(shopOrdinal=shop,firstInitial=shop==1,paidIndex=0,stock=EMPTY_STOCK,shopReturnPhase="ADVANCE")
    return replace(s,**kw),replace(latent,gC=nxt[0],fC=nxt[1])


def _event_draw(s: PublicState, rng: Random) -> PublicState:
    eligible = [(eid,row[0]) for eid,row in sorted(EVENT_DATA.items()) if row[0]>0 and (eid not in s.seen or eid==121)]
    if not eligible:
        raise ModelGap("EVENT_POOL_EMPTY")
    if s.floor < 5 and 105 not in s.seen and _bern(rng,2,3):
        eid = 105
    else:
        eid = eligible[_weighted_int(rng,tuple(w for _,w in eligible))][0]
    return replace(s,phase="EVENT",eventId=eid,eventOptions=EVENT_DATA[eid][1],seen=s.seen if eid==121 else tuple(sorted(set(s.seen)|{eid})))


def advance_to_decision(s: PublicState, rng: Random, latent: CoinLatent | None=None) -> PublicState:
    """Sample only forced route steps, stopping at the next visible decision."""
    latent = sample_latent(s,rng) if latent is None else latent
    while s.phase in FORCED_PHASES:
        if s.phase == "ADVANCE":
            s,latent = _advance(s,rng,latent)
        elif s.phase == "CORE":
            s = replace(s,phase="ADVANCE")
        elif s.phase == "DRAW":
            s = _regular_page(s,rng)
        elif s.phase == "EVENT_DRAW":
            s = _event_draw(s,rng)
        elif s.phase == "SHOP_UNSEEN":
            s = _shelf(s,rng,initial=True)
    return s


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj,Fraction):
        return {"numerator":obj.numerator,"denominator":obj.denominator}
    if is_dataclass(obj):
        return {f.name:to_jsonable(getattr(obj,f.name)) for f in fields(obj)}
    if isinstance(obj,(tuple,list)):
        return [to_jsonable(x) for x in obj]
    if isinstance(obj,dict):
        return {str(k):to_jsonable(v) for k,v in obj.items()}
    return obj
