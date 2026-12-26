"""NumPy forward pass and input layout for the shipped one-network weights.

One read evaluates every option, including its immediate gains. The state
encoder ignores vacant cards and sold goods. See inputs.py for the conversion
from observed tower state to FACTS and OPTION.
"""
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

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
ITEMS, STEP, LEVELS = 76, 15, 5             # kinds of places of a potential; notes from one concerto level to the next; levels
CURVE, NOTHING = 6, 30000                   # the least that one, two, ... six more concerto levels cost on this shelf
NOTES, PLENTY = 3, 1000                     # the kind of a good that is notes; how many are held where a concerto asks for fewer than three
CONCERTOS, GOODS = slice(4, 10), 10         # the rows of what there is: the run, three roles, six concertos, then the goods, then the cards
EQUAL = 3e-5                                # values this close are equal: two cards that are the same differ by rounding (up to 4e-6)


def floats(x):
    return np.array(x, np.float32)


KNOTS = floats((-200, 0, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200, 230, 260, 300, 340, 380, 420, 480, 540, 620, 740, 860, 1000, 1200,
                1400, 1700, 2000, 2400, 2800, 3300, 4000))
PRICES = floats((0, 60, 120, 180, 260, 340, 540, 740))
TWICE = floats([(.31, .61, .91, 1.)[i % 4] * (i < 20) for i in range(24)])
RISES = floats([STEP * i for i in range(LEVELS)])                                   # from the first threshold of a concerto to each
MAIN = floats([[1], [0], [0]])                                                      # the first of the three roles is the main one
SUBSETS = floats([[i >> j & 1 for j in range(8)] for i in range(256)])              # the goods in a basket
EYE = {n: np.eye(n, dtype=np.float32) for n in (3, 4, 5, 6, 7, 8, 11, 13, 29, 47)}


def gives(oid):
    """The notes that an event's option gives for certain, by type (1-13)."""
    return [(5 if oid < 10800 else 10) * (oid % 100 == t) if 10701 <= oid <= 10707 or 10801 <= oid <= 10807 else 0 for t in range(14)]


GIVES = floats([gives(oid) for oid in EVENT_IDS])


# ---------------------------------------------------------------- numbers as the network takes them


def clamp(x, low, high):
    return np.minimum(np.maximum(x, low), high)


def steps(x):
    """How far a number has come between each knot and the next: a bend at every one of them."""
    return clamp((x[..., None] - KNOTS[:-1]) / (KNOTS[1:] - KNOTS[:-1]), 0, 1)


def hot(x, n):
    """1 at the place of a number and 0 elsewhere; beyond the ends counts as the end."""
    return EYE[n][min(max(x, 0), n - 1)] if isinstance(x, int) else EYE[n].take(x.astype(np.intp), 0, mode="clip")


def columns(*parts):
    """Numbers of the same n things, (n,) each, side by side: (n, parts)."""
    return np.array(parts, np.float32).T


def join(*parts):
    return np.concatenate(parts, -1, dtype=np.float32)


# ---------------------------------------------------------------- what the rules say


def kinds():
    """Of each kind of place of a potential what is known, (ITEMS, 28), and what to count, (ITEMS, 4): whether it is owned, is
    open to enhancement, lacks one level or more, lacks two or more."""
    code = np.arange(ITEMS)
    own, pool = (code >= 2) & (code < 62), code >= 62
    q, level, lack, target = np.where(own, (code - 2) // 30, (code - 62) // 7), (code - 2) % 30 // 6 + 1, (code - 2) % 6, (code - 62) % 7
    known = np.column_stack((code == 0, code == 1, own, pool, (own | pool) & (q == 1), own & (lack > 0), own & (lack > 1),
                             hot(level, 6) * own[:, None], hot(lack, 6) * own[:, None], hot(target, 7) * pool[:, None],
                             own * lack / 5, pool * target / 6))
    return known.astype(np.float32), columns((code > 0) & (code < 62), own, own & (lack > 0), own & (lack > 1))


def owned(quality, target, level):
    """The kind of a potential that is owned."""
    return 1 if level >= 6 else 2 + 30 * quality + 6 * max(level - 1, 0) + min(max(target - level, 0), 5)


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
def setup(concerto, drop):
    """What stays the same for a whole game, from the bytes of the two fields."""
    concerto, drop = np.frombuffer(concerto, np.uint8).reshape(6, 4).astype(np.intp), np.frombuffer(drop, np.uint8)
    base, types = concerto[:, 0].astype(np.float32), concerto[:, 1:].T
    real = types > 0
    asks = ((np.arange(14)[:, None, None] == types) & real).astype(np.float32)      # (14, 3, 6): is this note of that type; type 0 is none
    uses = asks.sum(1)                                                              # (14, 6): does the concerto ask for that type
    many = uses.sum(1)                                                              # (14,): how many concertos do
    return SimpleNamespace(
        base=base, types=types, real=real[..., None], asks=asks, uses=uses, unused=(many[1:] == 0).astype(np.float32),
        gives=GIVES[:, types], which=np.stack((np.append(0, drop)[types], types > 7, types == 3), -1),
        shared=np.stack((many[types] / 3, np.broadcast_to(base == 10, (3, 6))), -1), first=columns(base == 10, base == 15))


@lru_cache(8)
def curve(goods, notes, concerto, drop):
    """(CURVE,): the least coins that bring so many more levels in all from the notes on the shelf. It takes the bytes of the
    fields, of the goods only the notes: they rarely change within a shop, and then it answers from memory."""
    s = setup(concerto, drop)
    _, kind, many, price = np.frombuffer(goods, np.int16).reshape(-1, 4).T
    sets = SUBSETS[:1 << len(price), :len(price)]                                   # every choice of goods
    have = held(np.frombuffer(notes, np.uint8), s.types)
    then = have + (sets @ (s.asks[kind] * many[:, None, None]).reshape(-1, 18)).reshape(-1, 3, 6)
    gain = level_of(then, s.base).sum(-1) - level_of(have, s.base).sum()
    enough = gain >= np.arange(1, CURVE + 1)[:, None]                               # (CURVE, choices)
    return np.where(enough, sets @ price.astype(np.float32), np.float32(NOTHING)).min(1)


# ---------------------------------------------------------------- layers


def silu(x):
    """x / (1 + exp(-x)), written over x."""
    y = np.negative(x)
    np.exp(y, out=y)
    y += 1
    return np.divide(x, y, out=x)


class Linear:
    """x @ weight + bias. The weights are turned round once at load, (in, out), as BLAS reads them fastest."""

    def __init__(self, w, name):
        self.weight, self.bias = np.ascontiguousarray(w[name + ".weight"].T), w.get(name + ".bias")

    def __call__(self, x):
        y = x @ self.weight
        if self.bias is not None:
            y += self.bias
        return y


class Mlp:
    def __init__(self, w, name, first=0):
        self.one, self.two = Linear(w, f"{name}.{first}"), Linear(w, f"{name}.{first + 2}")

    def __call__(self, x):
        return self.two(silu(self.one(x)))


class Norm:
    """Every row less its mean, over its spread, times weight, plus bias."""

    def __init__(self, w, name):
        self.weight, self.bias = w[name + ".weight"], w[name + ".bias"]
        self.even = np.full((len(self.bias), 1), 1 / len(self.bias), np.float32)    # x @ even: the mean of every row

    def __call__(self, x):
        y = x - x @ self.even
        y /= np.sqrt((y * y) @ self.even + np.float32(1e-5))
        y *= self.weight
        y += self.bias
        return y


class Attend:
    """What there is looks at what there is (no memory given), or options at that; then each by itself."""

    def __init__(self, w, name, heads):
        self.heads = heads
        self.q, self.kv, self.out = (Linear(w, f"{name}.{part}") for part in ("q", "kv", "out"))
        self.norm, self.ff_norm, self.ff = Norm(w, name + ".norm"), Norm(w, name + ".ff.0"), Mlp(w, name + ".ff", 1)

    def split(self, x):
        return x.reshape(len(x), self.heads, -1).transpose(1, 0, 2)

    def __call__(self, x, memory=None):
        n, d = x.shape
        y = self.norm(x)
        kv = self.kv(y if memory is None else memory)
        q, k, v = self.split(self.q(y)), self.split(kv[:, :d]), self.split(kv[:, d:])
        a = q @ k.transpose(0, 2, 1)                                                # (heads, n, what is looked at)
        a /= np.float32((d / self.heads) ** .5)
        a -= a.max(-1, keepdims=True)
        np.exp(a, out=a)
        a /= a.sum(-1, keepdims=True)
        x = x + self.out((a @ v).transpose(1, 0, 2).reshape(n, d))
        x += self.ff(self.ff_norm(x))
        return x


# ---------------------------------------------------------------- the network


class Actor:
    def __init__(self, shape, w):
        """shape: the sizes, as `Whole` takes them; w: its tensors by name."""
        self.shape = shape
        for name in ("role", "need", "concerto", "good", "card", "run", "option", "points", "all_points", "all_levels"):
            setattr(self, name, Mlp(w, name))
        for name in ("take_card", "take_good", "still", "short", "pair_option", "pair_concerto", "pair_after", "levels"):
            setattr(self, name, Linear(w, name))
        self.encoder = [Attend(w, f"encoder.{i}", shape["heads"]) for i in range(shape["layers"])]
        self.reader = [Attend(w, f"reader.{i}", shape["heads"]) for i in range(shape["reads"])]
        self.norm, self.memory = Norm(w, "norm"), Norm(w, "memory")
        known, self.counted = kinds()
        self.table = Mlp(w, "item")(known)                                          # (ITEMS, item): what is learned of each kind of place
        self.events = join(w["event.weight"], w["outcomes"])                        # what is learned and what is known of an event's option

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            shape = {name[6:]: int(z[name]) for name in z.files if name.startswith("shape.")}
            return cls(shape, {name: z[name].astype(np.float32) for name in z.files if not name.startswith("shape.")})

    @np.errstate(over="ignore")                                                     # in silu, where x / infinity is the 0 that is meant
    def read(self, facts, options):
        """How many points, (n,), and levels of each concerto, (n, 6), are still to come with each option, its own included."""
        f = self.rules(facts)
        return self.decode(f, self.encode(facts, f), options)

    def rules(self, facts):
        """What is certain of the state, for `encode` and `decode`."""
        s = setup(facts["concerto"].tobytes(), facts["drop"].tobytes())
        run = SimpleNamespace(**dict(zip(RUN, facts["run"].tolist())))
        have, goods = held(facts["notes"], s.types), facts["goods"]
        shelf = np.flatnonzero(goods[:, 0])                                         # the places of the goods that are there
        kind, note, many, price = goods[shelf].T
        # by place: new, role, quality, target, level before, level shown
        cards = {i: card for i, card in enumerate(facts["cards"].tolist(), 1) if card[1]}
        return SimpleNamespace(
            s=s, run=run, coins=np.float32(run.coins), weight=float(facts["weight"]), have=have, level=level_of(have, s.base),
            short=short_of(have, s.base), shelf=shelf, kind=kind, note=note, many=many, price=price.astype(np.float32),
            add=s.asks[note] * many[:, None, None].astype(np.float32),                                                  # (goods, 3, 6)
            cards=cards, worth=[min(cards[i][5], cards[i][3]) - min(cards[i][4], cards[i][3]) if i in cards else 0 for i in range(4)],
            curve=curve(goods[goods[:, 0] == NOTES].tobytes(), *(facts[name].tobytes() for name in ("notes", "concerto", "drop"))))

    def encode(self, facts, f):
        """What there is, a row each: the run, three roles, six concertos, the goods and the cards that are there."""
        s, r, coins = f.s, f.run, f.coins
        code = facts["potential"]
        counts = self.counted[code].reshape(3, 12, 4).sum(1)
        role = self.role(join(self.table[code].reshape(3, 12, -1).sum(1), hot(counts[:, 0], 13), hot(counts[:, 1], 13), MAIN))
        # an enhancement raises three of the open potentials, sometimes one of them by two
        m, u, v = counts[:, 1:].sum(0).tolist()                                     # open, of these lacking a level, lacking two

        def none(k):
            """The chance that none of the three is one of k."""
            chance = 1.
            for j in range(3):
                chance *= max(m - k - j, 0) / (m - j) if m > j else 1
            return chance
        double = float(facts["enhance"].astype(np.float32) @ TWICE)
        enhance = m / 36, u / 36, v / 36, 1 - none(u), double, double * (1 - none(v)), m > 0, m > 2
        # concertos and the notes each asks for
        far = (f.have[..., None] - s.base[:, None] - RISES) / STEP + 1                                                  # (3, 6, 5)
        pair = join(clamp(far, 0, 1), clamp(far / -5, 0, 1), np.minimum(f.have, 100)[..., None] / 75, s.which,
                    f.add.sum(0)[..., None] / 15, s.shared)
        need = (self.need(pair.reshape(18, -1)).reshape(3, 6, -1) * s.real).sum(0)
        concerto = self.concerto(join(need, hot(f.level, 6), f.short / 45, s.first))
        # goods and cards
        alone = level_of(f.have + f.add, s.base) - f.level                          # what each would bring by itself
        room = coins - f.price
        good = self.good(join(hot(f.kind, 4), columns(f.many / 15, f.price / 400, room >= 0, clamp(room / 500, -1, 2)), s.uses[f.note],
                              alone, columns(alone.sum(-1), f.note > 7, f.note == 3)))
        cards = []
        for i, (new, whose, quality, target, before, shown) in f.cards.items():
            was = 62 + 7 * quality + target if new else owned(quality, target, before)
            cards.append(join(self.table[was], self.table[owned(quality, target, shown)], hot(whose - 1, 3), hot(before, 7), hot(shown, 7),
                              (new, f.worth[i] / 3, max(target - shown, 0) / 6)))
        # the run
        w, some = f.weight, f.curve < NOTHING
        token = self.run(join(
            hot(r.phase, 4), hot(r.node, 47), hot(r.price, 8), hot(r.restocks, 3), hot(r.h, 11), hot(r.k, 5), hot(r.rarity, 4),
            hot(r.surprises, 5), hot(r.late, 3), (r.P, r.Q, r.redraw, r.recovery, r.early, r.middle), steps(coins),
            (w / 2, (max(w, 0) / 2) ** .5, w > 0, min(w * 10, 1), min(w * 2, 1)), hot(r.event, 29), facts["seen"], facts["enhance"],
            facts["fight"], facts["failures"], enhance, (facts["notes"] @ s.unused / 100, f.level.sum() / 14), some, f.curve <= coins,
            np.where(some, clamp((coins - f.curve) / 300, -1, 1), -1)))
        x = np.concatenate([token[None], role, concerto, good] + ([self.card(np.array(cards))] if cards else []))
        for block in self.encoder:
            x = block(x)
        return self.memory(x)

    def decode(self, f, x, o):
        """The points still to come with each option, (n,), and the levels, (n, 6)."""
        s, r, w, n, kind = f.s, f.run, f.weight, len(o), o["kind"]
        sets = SUBSETS[o["basket"]][:, f.shelf]                                     # (n, goods)
        cost = o["price"] + sets @ f.price
        left = f.coins - cost
        have = f.have + (sets @ f.add.reshape(-1, 18)).reshape(n, 3, 6) + s.gives[o["event"]]
        after, short = level_of(have, s.base), short_of(have, s.base)
        gain = after - f.level
        more = gain.sum(-1)
        stays = ((kind != RESTOCK) & (kind != LEAVE))[:, None]
        there = (f.curve < NOTHING) & stays
        worth = floats(f.worth)[o["card"]]
        # what the coins left could still pay: the next enhancements, another shelf, each of the other goods
        next_ = np.minimum(r.price + (kind == ENHANCE), 7)
        cost1 = PRICES[next_]
        cost2 = cost1 + PRICES[np.minimum(next_ + 1, 7)]
        gap = lambda c: clamp((left - c) / 300, -1, 1)
        q = self.option(join(
            hot(kind, 8), self.events[o["event"]], steps(left), gain, (left[:, None] >= f.curve) & there,
            clamp((left[:, None] - f.curve) / 300, -1, 1) * there, there,
            columns(cost / 500, worth / 3, more / 3, more * w / 3, sets.sum(-1) / 4), np.full((n, 2), (w / 2, w > 0), np.float32),
            columns(left >= cost1, gap(cost1), left >= cost2, gap(cost2), next_ == 0, next_ / 7, left >= 100, left >= 200),
            hot(r.restocks - (kind == RESTOCK), 3)))
        first = GOODS + len(f.shelf)                                                # the row of the first card
        goods, cards = x[GOODS:first], np.zeros((4, x.shape[1]), np.float32)         # cards by place, 0: none
        cards[list(f.cards)] = self.take_card(x[first:])
        q += cards[o["card"]]
        pick = sets + (o["good"][:, None] == f.shelf + 1)
        rest = (pick == 0) & stays
        room = (left[:, None] - f.price) / 300
        q += pick @ self.take_good(goods)
        q += (rest & (room >= 0)) @ self.still(goods)
        q += (rest * clamp(room, -1, 1)) @ self.short(goods)
        for block in self.reader:
            q = block(q, x)
        q = self.norm(q)
        pair = self.pair_after(join(hot(after, 6), short / 45, gain[..., None]).reshape(n * 6, -1)).reshape(n, 6, -1)
        pair += self.pair_option(q)[:, None]
        pair += self.pair_concerto(x[CONCERTOS])
        # what is told of the option, what of the state whatever is chosen, and what the option brings for certain
        return (self.points(q)[:, 0] + self.all_points(x[0]) + worth,
                self.levels(silu(pair.reshape(n * 6, -1))).reshape(n, 6) + self.all_levels(x[CONCERTOS])[:, 0] + gain)
