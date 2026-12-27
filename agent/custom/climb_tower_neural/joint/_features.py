"""Feature layout and settlement rules shared by the encoder, network and shop."""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ..critic.environment import sim


RUN = ("phase", "node", "coins", "price", "restocks", "P", "Q", "h", "k", "rarity", "redraw", "event", "shelf", "surprises",
       "recovery", "early", "middle", "late", "options")
FACTS = np.dtype([("run", "i2", len(RUN)), ("seen", "u1", 28), ("enhance", "f2", 24), ("fight", "f2", 24), ("failures", "f2", 5),
                  ("potential", "u1", 36), ("cards", "u1", (3, 6)), ("goods", "i2", (8, 4)), ("notes", "u1", 13), ("drop", "u1", 13),
                  ("concerto", "u1", (6, 4)), ("weight", "f4")])
OPTION = np.dtype([("kind", "u1"), ("card", "u1"), ("good", "u1"), ("event", "u1"), ("price", "i2"), ("basket", "u1")])
KINDS = "SELECT", "REROLL", "BUY", "ENHANCE", "RESTOCK", "LEAVE", "EVENT_OPTION", "SKIP_EVENT"
SELECT, REROLL, BUY, ENHANCE, RESTOCK, LEAVE = range(6)
EVENT_IDS = (
    0, 10101, 10102, 10103, 10201, 10202, 10203, 10204, 10301, 10302, 10401, 10402, 10403, 10501, 10502, 10503, 10601, 10602, 10603,
    10701, 10702, 10703, 10704, 10705, 10706, 10707, 10708, 10801, 10802, 10803, 10804, 10805, 10806, 10807, 10808, 10809, 10901, 10902,
    11001, 11002, 11101, 11102, 11201, 11202, 11301, 11302, 11303, 11401, 11402, 11403, 11404, 11405, 11501, 11502, 11503, 11504, 11505,
    11601, 11602, 11603, 11604, 11605, 11701, 11702, 11801, 11802, 11901, 11902, 12001, 12002, 12101, 12102, 12201, 12202, 12301, 12302,
    12401, 12402, 12501, 12502, 12503, 12601, 12602, 12701, 12702, 12801, 12802)
POOL_BASE = 67  # 0 is empty, 1..6 are full and 7..66 are held below level six.
ITEMS, STEP, LEVELS = POOL_BASE + 14, 15, 5  # kinds of places of a potential; notes from one concerto level to the next; levels
CURVE, NOTHING = 6, 30000  # the least that one, two, ... six more concerto levels cost on this shelf
FURTHER, NO_WAY = 3, 255  # how many notes one, two, three more of them are short of
RAISES = 4  # how many points the best card of a page may bring at once, or more
MOVES, SWAPS = 5, 15  # at the end of a game: levels moved between potentials, and notes exchanged for others
FAR = 1000  # more notes than there ever are: what cannot be
NOTES, PLENTY = 3, 1000  # the kind of a good that is notes; how many are held where a concerto asks for fewer than three
CONCERTOS, GOODS = slice(4, 10), 10  # the rows of what there is: the run, three roles, six concertos, then the goods, then the cards
EQUAL = 3e-5  # values this close are equal: two cards that are the same differ by rounding (up to 4e-6)


def floats(x):
    return np.array(x, np.float32)


KNOTS = floats((-200, 0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 230, 260, 300, 340, 380, 420, 480, 540, 620, 740, 860, 1000, 1200,
                1400, 1700, 2000, 2400, 2800, 3300, 4000))
PRICES = floats((0, *sim.PRICES))
WEIGHTS = floats((0, .25, .5, 1, 2, 3, 4, 5))
TWICE = floats([sim.enhancement_probability(g, f) for g in range(6) for f in range(4)])
RISES = floats([STEP * i for i in range(LEVELS)])  # from the first threshold of a concerto to each
MAIN = floats([[1], [0], [0]])  # the first of the three roles is the main one
SUBSETS = floats([[i >> j & 1 for j in range(8)] for i in range(256)])  # the goods in a basket
BITS = floats([1 << j for j in range(8)])
ONE = np.eye(6, dtype=np.int16)[:, :, None]
EYE = {n: np.eye(n, dtype=np.float32) for n in (3, 4, 5, 6, 7, 8, 11, 13, 14, 29, 47)}


def gives(oid):
    """The notes that an event's option gives for certain, by type (1-13)."""
    return [(5 if oid < 10800 else 10) * (oid % 100 == t) if 10701 <= oid <= 10707 or 10801 <= oid <= 10807 else 0 for t in range(14)]


GIVES = floats([gives(oid) for oid in EVENT_IDS])



def clamp(x, low, high):
    return np.minimum(np.maximum(x, low), high)


def steps(x, knots=KNOTS):
    """How far a number has come between each knot and the next: a bend at every one of them."""
    return clamp((x[..., None] - knots[:-1]) / (knots[1:] - knots[:-1]), 0, 1)


def hot(x, n):
    """1 at the place of a number and 0 elsewhere; beyond the ends counts as the end."""
    return EYE[n][min(max(x, 0), n - 1)] if isinstance(x, int) else EYE[n].take(x.astype(np.intp), 0, mode="clip")


def columns(*parts):
    """Numbers of the same n things, (n,) each, side by side: (n, parts)."""
    return np.array(parts, np.float32).T


def join(*parts):
    return np.concatenate(parts, -1, dtype=np.float32)



def kinds():
    """Of each kind of place of a potential what is known, (ITEMS, 34), and what to count, (ITEMS, 6): whether it is owned, is open to
    enhancement, lacks one level or more, lacks two or more; the levels that it can give away, and those that it still takes."""
    code = np.arange(ITEMS)
    full, own, pool = (code > 0) & (code < 7), (code >= 7) & (code < POOL_BASE), code >= POOL_BASE
    q, level, target = np.where(own, (code - 7) // 30, (code - POOL_BASE) // 7), (code - 7) % 30 // 6 + 1, (code - POOL_BASE) % 7
    aim = np.where(full, code, (code - 7) % 6 + 1)
    lack, spare = own * np.maximum(aim - level, 0), np.where(full, 6 - aim, own * np.maximum(level - aim, 0))
    known = np.column_stack((code == 0, full, own, pool, (own | pool) & (q == 1), lack > 0, lack > 1,
                             hot(level, 6) * own[:, None], hot(lack, 6) * own[:, None], hot(target, 7) * pool[:, None],
                             lack / 5, pool * target / 6, hot(spare, 6)[:, 1:], spare / 5))
    return known.astype(np.float32), columns(full | own, own, lack > 0, lack > 1, spare, lack)


def raises():
    """Of each kind of place of a potential whether it is a rare or a common one of the pool or of those open to raises, (ITEMS, 4); and what
    raises change in what it counts, can give away and still takes, (ITEMS, 3, 3): by one level and by two, or from the pool to the first,
    the second and the third."""
    code = np.arange(ITEMS)
    own, pool = (code >= 7) & (code < POOL_BASE), code >= POOL_BASE
    q, level = np.where(own, (code - 7) // 30, (code - POOL_BASE) // 7), np.where(own, (code - 7) % 30 // 6 + 1, 0)[:, None]
    target = np.where(own, (code - 7) % 6 + 1, (code - POOL_BASE) % 7)[:, None]
    to = np.minimum(level + 1 + np.arange(3), 6)
    changes = [of(to) - of(level) for of in (lambda x: np.minimum(x, target), lambda x: np.maximum(x - np.maximum(target, 1), 0),
                                             lambda x: np.maximum(target - x, 0) * (x > 0))]
    return (columns(*(some & (q == k) for some in (pool, own) for k in (0, 1))),
            np.stack(changes, -1).astype(np.float32) * (own | pool)[:, None, None])


PLACE, RAISED = raises()
MANY = np.arange(1, RAISES + 1)


def owned(quality, target, level):
    """The kind of a potential that is owned."""
    return max(target, 1) + (0 if level >= 6 else 6 + 30 * quality + 6 * max(level - 1, 0))


def pooled(quality, target):
    """Each quality has seven targets, including unmarked cards."""
    return POOL_BASE + 7 * quality + target


def movable(give, take):
    """The levels that are moved between potentials at the end."""
    return min(give, take, MOVES)


def held(notes, types):
    """How many of each of its notes there are for every concerto, (3, 6), plenty where it asks for fewer. notes: (13,)."""
    return np.concatenate(((PLENTY,), notes), dtype=np.float32)[types]


def level_of(have, base):
    """The level of each concerto, (..., 6). have: its notes, (..., 3, 6); base: its first threshold, 0 if there is none."""
    return clamp(np.floor((have.min(-2) - base) / STEP) + 1, 0, LEVELS) * (base > 0)


def short_of(have, base):
    """What all notes of each concerto together are short of for each level, (..., 6, 5)."""
    return np.maximum(base[:, None] + RISES - have[..., None], 0).sum(-3)


@lru_cache(8)
def setup(concerto):
    """Compile the six concerto slots in the same note order as the inventory."""
    concerto = np.frombuffer(concerto, np.uint8).reshape(6, 4).astype(np.intp)
    base, types = concerto[:, 0].astype(np.float32), concerto[:, 1:].T
    real = types > 0
    asks = ((np.arange(14)[:, None, None] == types) & real).astype(np.float32)  # (14, 3, 6): is this note of that type; type 0 is none
    uses = asks.sum(1)  # (14, 6): does the concerto ask for that type
    many = uses.sum(1)  # (14,): how many concertos do
    return SimpleNamespace(
        base=base, types=types, real=real[..., None], asks=asks, uses=uses, unused=(many[1:] == 0).astype(np.float32),
        gives=GIVES[:, types],
        shared=np.stack((many[types] / 3, np.broadcast_to(base == 10, (3, 6))), -1), first=columns(base == 10, base == 15),
        most=(uses * (base + RISES[-1])).max(1)[1:],  # (13,): of each type, what is asked for at most
        base16=concerto[:, :1].astype(np.int16), real6=concerto[:, :1] > 0,  # (6, 1)
        asked=(uses > 0).T[:, 1:, None].astype(np.int16))  # (6, 13, 1): which types a concerto asks for


def current_levels(notes, s):
    """Return stock per requirement and six levels before exchanges, batched by column."""
    full = np.concatenate((np.full((1, notes.shape[1]), FAR, np.int16), notes))[s.types]  # (3, 6, n)
    now = np.minimum(np.maximum((full.min(0) - s.base16) // STEP + 1, 0), LEVELS) * s.real6
    return full, now


def thresholds(levels, s):
    """How many of each required type a concerto needs to keep its level."""
    return np.where(levels > 0, s.base16 + STEP * (levels - 1), 0)


def ways(notes, now, rises, s, falls):
    """The best way for each of n stocks. notes: (13, n); now: the levels as they stand, (6, n); rises: whether a concerto alone could rise.
    falls: whether one may also give up a level for others. Returns the levels, how many notes are exchanged, and whether a way failed only
    for want of notes in all."""
    up, down = rises.any(1), falls & (now > 0).any(1)
    stay = thresholds(now, s)
    need = (np.where(down[:, None], 0, stay)[:, None] * s.asked).max(0)[:, None]  # (13, ways, n): of those first that go no way but one
    change = np.zeros((6, 1), np.int16)  # (6, ways)
    for k in np.flatnonzero(up | down)[::-1]:  # so the first concerto goes through its changes last
        parts, by = [need], [change]
        if down[k]:
            parts = [np.maximum(need, x * s.asked[k][:, None]) for x in (stay[k], np.where(now[k] > 1, stay[k] - STEP, FAR * (now[k] == 0)))]
            by = [change, change - ONE[k]]
        if up[k]:
            parts.insert(0, np.maximum(need, np.where(rises[k], s.base16[k] + STEP * now[k], FAR) * s.asked[k][:, None]))
            by.insert(0, change + ONE[k])
        need, change = np.concatenate(parts, 1), np.concatenate(by, 1)
    moved, few = np.maximum(need - notes[:, None], 0).sum(0), need.sum(0) > notes.sum(0)  # (ways, n)
    able = moved <= SWAPS
    way = np.where(able & ~few, change.sum(0)[:, None] * 64 - moved, -FAR).argmax(0)
    return now + change[:, way], moved[way, np.arange(len(way))], (able & few).any(0)


def settled(notes, s, *, current=None):
    """The levels of the six concertos in the end, (6, n), and how many notes are exchanged for them. notes: (13, n). A concerto rises by
    one level at most, for the next takes STEP more of a note that is short already, and one that lacks more than SWAPS does not at all."""
    full, now = current_levels(notes, s) if current is None else current
    rises = (np.maximum(s.base16 + STEP * now - full, 0).sum(0) <= SWAPS) & (now < LEVELS) & s.real6
    if not rises.any():
        return now, np.zeros(notes.shape[1], np.int64)
    best, moved, few = ways(notes, now, rises, s, False)
    if few.any():  # then one or another may have to give way
        best[:, few], moved[few], _ = ways(notes[:, few], now[:, few], rises[:, few], s, True)
    return best, moved


def further(notes, levels, s):
    """How many notes are short of one, two, ... more levels in all than `levels`, (FURTHER, n), those that are exchanged included. No concerto
    rises by more than two levels beyond what its notes give."""
    _, now = current_levels(notes, s)
    lack, rise = np.zeros((13, 1, notes.shape[1]), np.int16), np.zeros((1, 1), int)  # by way
    for k in np.flatnonzero(s.real6):
        needs = [np.where(now[k] + by > LEVELS, FAR, s.base16[k] + STEP * (now[k] + by - 1)) for by in (1, 2)]
        lack = np.concatenate([lack, *(np.maximum(lack, np.maximum(x * s.asked[k] - notes, 0)[:, None]) for x in needs)], 1)
        rise = np.concatenate((rise, rise + 1, rise + 2))
    short, more = lack.sum(0), rise - (levels.sum(0) - now.sum(0))
    return np.stack([np.where(more == by, short, NO_WAY).min(0) for by in range(1, FURTHER + 1)]).clip(0, NO_WAY)


@lru_cache(8)
def shelves(goods, notes, concerto, counts):
    """What notes come to in the end with every choice of those on the shelf: the levels, (choices, 6), first of them with none; how many
    notes are exchanged then, and how many are short of further levels, (choices, 1 + FURTHER); and the least coins that bring one, two, ...
    more levels in all, (CURVE,). It takes the bytes of the fields, of the goods only the notes, and whether a level counts: they rarely
    change within a shop, and then it answers from memory."""
    s = setup(concerto)
    _, kind, many, price = np.frombuffer(goods, np.int16).reshape(-1, 4).T
    sets = SUBSETS[:1 << len(price), :len(price)]  # every choice of goods
    stock = np.repeat(np.frombuffer(notes, np.uint8).astype(np.int16)[:, None], len(sets), 1)
    for good, (k, n) in enumerate(zip(kind, many)):
        stock[k - 1] += sets[:, good].astype(np.int16) * n
    levels, moved = settled(stock, s)
    gain = levels.sum(0) - levels[:, 0].sum()
    enough = gain >= np.arange(1, CURVE + 1)[:, None]  # (CURVE, choices)
    short = further(stock, levels, s) if counts else np.full((FURTHER, len(sets)), NO_WAY)
    return (levels.T.astype(np.float32), np.concatenate((moved[None], short)).T.astype(np.float32),
            np.where(enough, sets @ price.astype(np.float32), np.float32(NOTHING)).min(1))


def ways_to(few):
    """How near further levels are. few: how many notes are exchanged and how many are short of more, (..., 1 + FURTHER)."""
    return join(clamp((few - SWAPS) / 15, -1, 2), clamp((few - SWAPS) / 5, -1, 1), few < SWAPS, few[..., 1:] == NO_WAY)


def miss_probabilities(good, many):
    """The chances that none of 0, 1, 2, 3 of them is good, drawn at once, (..., 4); where there are no more, no more are drawn."""
    out = [np.ones_like(good)]
    for j in range(3):
        out.append(out[-1] * np.where(many > j, np.maximum(many - good - j, 0) / np.maximum(many - j, 1), 1))
    return np.stack(out, -1)
