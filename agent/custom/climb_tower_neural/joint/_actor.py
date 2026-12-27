"""Single-network FP32 inference for a whole menu, including immediate gains."""
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import _features as ft
from ._features import clamp, columns, hot, join, steps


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
        self.even = np.full((len(self.bias), 1), 1 / len(self.bias), np.float32)  # x @ even: the mean of every row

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
        a = q @ k.transpose(0, 2, 1)  # (heads, n, what is looked at)
        a /= np.float32((d / self.heads) ** .5)
        a -= a.max(-1, keepdims=True)
        np.exp(a, out=a)
        a /= a.sum(-1, keepdims=True)
        x = x + self.out((a @ v).transpose(1, 0, 2).reshape(n, d))
        x += self.ff(self.ff_norm(x))
        return x


@dataclass(frozen=True, slots=True)
class Forecast:
    """Gains per option and the current adjustment, computed from the same inventory."""
    points: np.ndarray
    levels: np.ndarray
    moved: int
    settled: np.ndarray


class Actor:
    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            shape = {k.removeprefix("shape."): int(data[k]) for k in data.files if k.startswith("shape.")}
            weights = {k.removeprefix("net."): data[k] for k in data.files if k.startswith("net.")}
        return cls(shape, weights)

    def __init__(self, shape, w):
        for name in ("role", "need", "concerto", "good", "card", "run", "option", "points", "all_points", "all_levels", "ahead", "leaves"):
            setattr(self, name, Mlp(w, name))
        for name in ("take_card", "take_good", "still", "short", "pair_option", "pair_concerto", "pair_after", "levels"):
            setattr(self, name, Linear(w, name))
        self.encoder = [Attend(w, f"encoder.{i}", shape["heads"]) for i in range(shape["layers"])]
        self.reader = [Attend(w, f"reader.{i}", shape["heads"]) for i in range(shape["reads"])]
        self.norm, self.memory, self.at_once = Norm(w, "norm"), Norm(w, "memory"), w["at_once"]
        known, self.counted = ft.kinds()
        self.table = Mlp(w, "item")(known)  # (ITEMS, item): what is learned of each kind of place
        self.events = join(w["event.weight"], w["outcomes"])  # what is learned and what is known of an event's option
        self.whose, self.kept, self.rare, self.fresh = (w[name] for name in ("whose", "kept", "rare", "fresh"))

    @np.errstate(over="ignore")  # in silu, where x / infinity is the 0 that is meant
    def read(self, facts, options):
        f = self.rules(facts)
        points, levels = self.decode(f, self.encode(facts, f), options)
        present = f.s.base > 0
        return Forecast(points, levels[:, present], ft.movable(f.give, f.take), f.settled[0, present])

    def rules(self, facts):
        """What is certain of the state, for `encode` and `decode`."""
        s = ft.setup(facts["concerto"].tobytes())
        settled_, few, least = ft.shelves(facts["goods"][facts["goods"][:, 0] == ft.NOTES].tobytes(),
                                       *(facts[name].tobytes() for name in ("notes", "concerto")), bool(facts["weight"]))
        run = SimpleNamespace(**dict(zip(ft.RUN, facts["run"].tolist())))
        have, goods = ft.held(facts["notes"], s.types), facts["goods"]
        shelf = np.flatnonzero(goods[:, 0])  # the places of the goods that are there
        kind, note, many, price = goods[shelf].T
        # by place: new, role, quality, target, level before, level shown
        cards = {i: card for i, card in enumerate(facts["cards"].tolist(), 1) if card[1]}
        double = float(facts["enhance"].astype(np.float32) @ ft.TWICE)
        counts = self.counted[facts["potential"]]
        give, take = (int(x) for x in counts[:, 4:].sum(0))  # levels that potentials can give away, and still take
        worth, moved, gives, takes = np.zeros((4, 4), np.float32)  # of a card: what it counts, also when levels are moved,
        for i, (_, _, _, target, before, shown) in cards.items():  # and what it changes in what can be moved
            worth[i] = min(shown, target) - min(before, target)
            gives[i] = max(shown - max(target, 1), 0) - max(before - max(target, 1), 0)
            takes[i] = (max(target - shown, 0) if shown else 0) - (max(target - before, 0) if before else 0)
            moved[i] = worth[i] + ft.movable(give + gives[i], take + takes[i]) - ft.movable(give, take)
        return SimpleNamespace(
            s=s, run=run, coins=np.float32(run.coins), weight=float(facts["weight"]), have=have, level=ft.level_of(have, s.base),
            short=ft.short_of(have, s.base), shelf=shelf, kind=kind, note=note, many=many, price=price.astype(np.float32),
            add=s.asks[note] * many[:, None, None].astype(np.float32),  # (goods, 3, 6)
            stock=facts["notes"].astype(np.float32), counts=counts, give=give, take=take, settled=settled_, few=few, curve=least,
            cards=cards, worth=worth, moved=moved, gives=gives, takes=takes, double=double,
            page=self.prospects(facts, run, cards, double))

    def prospects(self, facts, run, cards, double):
        """The chances that the best card of the next page brings one, two, ... RAISES points at once or more, (4, 5 * RAISES): with the
        potentials as they are, and with each card taken; for any role, the main one, either support, and at an enhancement."""
        out = np.zeros((4, 5, ft.RAISES), np.float32)
        roles = np.arange(3)
        for i in (0, *cards):
            code, h = facts["potential"].astype(np.intp), run.h
            if i:
                new, whose, q, target, before, shown = cards[i]
                part = slice(12 * whose - 12, 12 * whose)
                same = np.flatnonzero(code[part] == (ft.pooled(q, target) if new else ft.owned(q, target, before)))
                code[part.start + same[:1]] = ft.owned(q, target, shown)
                h += new and shown == 3
            level = self.fresh[run.P, run.Q if h < 10 else 0, int(h >= 10)]  # (0-3, 3)
            some, place, counted = ft.RAISED[code], ft.PLACE[code], self.counted[code][:, 4:].sum(0)
            brings = some[..., 0] + np.minimum(np.minimum(counted[0] + some[..., 1], counted[1] + some[..., 2]), ft.MOVES) - ft.movable(*counted)
            good = (brings[..., None] >= ft.MANY).astype(np.float32)  # (36, 3, RAISES)
            many = place.reshape(3, 12, 4).sum(1)  # (3, 4)
            count = many.astype(np.intp)

            def of_so_many(k, each):
                """The chances that no card is good among 0, 1, 2, 3, some of them rare, (3, 0-3, RAISES)."""
                fail = ft.miss_probabilities((place[:, k:k + 2, None, None] * each[:, None]).reshape(3, 12, 2, -1, ft.RAISES).sum(1), many[:, k:k + 2, None, None])
                pairs = (fail[:, 0, ..., None] * fail[:, 1, ..., None, :]).reshape(3, -1, ft.RAISES, 16)
                return (pairs * self.rare[count[:, k], count[:, k + 1]][:, :, None]).sum(-1)
            have, open_ = ((code > 0) & (code < ft.POOL_BASE)).reshape(3, 12).sum(1), count[:, 2] + count[:, 3]
            fail = (of_so_many(0, (good[:, None] * level[None, :, :, None]).sum(2))[:, ::-1] * of_so_many(2, good[:, None, 0])
                    * self.kept[roles, have, np.minimum(open_, 3)][..., None]).sum(1)  # (3, RAISES)
            whose = self.whose[roles, have]
            # an enhancement raises three of the open potentials, sometimes all by two
            opened, m = place[:, 2:].sum(1), np.float32(open_.sum())
            once, twice = (ft.miss_probabilities((opened[:, None] * good[:, by]).sum(0), m)[:, 3] for by in (0, 1))
            out[i, 0], out[i, 1:4], out[i, 4] = whose @ fail / max(whose.sum(), 1e-6), fail, (1 - double) * once + double * twice
            out[i] = 1 - out[i]
        return out.reshape(4, -1)

    def encode(self, facts, f):
        """What there is, a row each: the run, three roles, six concertos, the goods and the cards that are there."""
        s, r, coins = f.s, f.run, f.coins
        code = facts["potential"]
        counts = f.counts.reshape(3, 12, 6).sum(1)
        role = self.role(join(self.table[code].reshape(3, 12, -1).sum(1), hot(counts[:, 0], 13), hot(counts[:, 1], 13), ft.MAIN))
        # an enhancement raises three of the open potentials, sometimes all by two
        m, u, v = counts[:, 1:4].sum(0).tolist()  # open, of these lacking a level, lacking two

        miss_one, miss_two = ft.miss_probabilities(np.array([u, v]), m)[:, 3]
        enhance = m / 36, u / 36, v / 36, 1 - miss_one, f.double, f.double * (1 - miss_two), m > 0, m > 2
        # concertos and the notes each asks for
        far = (f.have[..., None] - s.base[:, None] - ft.RISES) / ft.STEP + 1  # (3, 6, 5)
        which = np.stack((np.append(0, facts["drop"])[s.types], s.types > 7, s.types == 3), -1)
        pair = join(clamp(far, 0, 1), clamp(far / -5, 0, 1), np.minimum(f.have, 100)[..., None] / 75, which,
                    f.add.sum(0)[..., None] / 15, s.shared)
        need = (self.need(pair.reshape(18, -1)).reshape(3, 6, -1) * s.real).sum(0)
        off = f.settled[0] - f.level  # by exchanging notes
        concerto = self.concerto(join(need, hot(f.level, 6), f.short / 45, s.first, columns(off > 0, off < 0), f.short <= ft.SWAPS))
        # goods and cards
        alone = ft.level_of(f.have + f.add, s.base) - f.level  # what each would bring by itself
        room = coins - f.price
        good = self.good(join(hot(f.kind, 4), columns(f.many / 15, f.price / 400, room >= 0, clamp(room / 500, -1, 2)), s.uses[f.note],
                              alone, columns(alone.sum(-1), f.note > 7, f.note == 3)))
        cards = []
        for i, (new, whose, quality, target, before, shown) in f.cards.items():
            was = ft.pooled(quality, target) if new else ft.owned(quality, target, before)
            cards.append(join(self.table[was], self.table[ft.owned(quality, target, shown)], hot(whose - 1, 3), hot(before, 7), hot(shown, 7),
                              (new, f.worth[i] / 3, max(target - shown, 0) / 6, f.moved[i] / 3, f.gives[i] / 5, f.takes[i] / 5)))
        # the run
        w, some = f.weight, f.curve < ft.NOTHING
        token = self.run(join(
            hot(r.phase, 4), hot(r.node, 47), hot(r.price, 8), hot(r.restocks, 3), hot(r.h, 11), hot(r.k, 5), hot(r.rarity, 4),
            hot(r.surprises, 5), hot(r.late, 3), (r.P, r.Q, r.redraw, r.recovery, r.early, r.middle), steps(coins),
            (w / 2, (max(w, 0) / 2) ** .5, w > 0, min(w * 10, 1), min(w * 2, 1)), hot(r.event, 29), facts["seen"], facts["enhance"],
            facts["fight"], facts["failures"], enhance, (facts["notes"] @ s.unused / 100, f.level.sum() / 14), some, f.curve <= coins,
            np.where(some, clamp((coins - f.curve) / 300, -1, 1), -1), hot(f.give, 6), hot(f.take, 6),
            (ft.movable(f.give, f.take) / 5, f.give / 10, f.take / 20, f.settled[0].sum() / 14, f.few[0, 0] / ft.SWAPS,
             min(np.maximum(f.stock - s.most, 0).sum(), ft.SWAPS) / ft.SWAPS), steps(np.float32(w), ft.WEIGHTS)))
        token += self.ahead(join(ft.ways_to(f.few[0]), f.page[0]))
        x = np.concatenate([token[None], role, concerto, good] + ([self.card(np.array(cards))] if cards else []))
        for block in self.encoder:
            x = block(x)
        return self.memory(x)

    def decode(self, f, x, o):
        """The points still to come with each option, (n,), and the levels, (n, 6)."""
        s, r, w, n, kind = f.s, f.run, f.weight, len(o), o["kind"]
        sets = ft.SUBSETS[o["basket"]][:, f.shelf]  # (n, goods)
        cost = o["price"] + sets @ f.price
        left = f.coins - cost
        have = f.have + (sets @ f.add.reshape(-1, 18)).reshape(n, 3, 6) + s.gives[o["event"]]
        after, short = ft.level_of(have, s.base), ft.short_of(have, s.base)
        gain = after - f.level
        more = gain.sum(-1)
        # the same of what it comes to in the end
        notes = f.kind == ft.NOTES
        choice = (sets[:, notes] @ ft.BITS[:notes.sum()]).astype(np.intp)
        then, few = f.settled[choice], f.few[choice]
        for i in np.flatnonzero(ft.GIVES[o["event"]].any(1)):
            all_ = (f.stock + ft.GIVES[o["event"][i], 1:]).astype(np.int16)[:, None]
            levels, moved_ = ft.settled(all_, s)
            then[i], few[i, 0] = levels[:, 0], moved_[0]
            if w:
                few[i, 1:] = ft.further(all_, levels, s)[:, 0]
        more_then = then - f.settled[0]
        most_then = more_then.sum(-1)
        stock = f.stock + sets @ (ft.EYE[14][f.note, 1:] * f.many[:, None]) + ft.GIVES[o["event"], 1:]
        others = np.minimum(np.maximum(stock - s.most, 0).sum(-1), ft.SWAPS)
        stays = ((kind != ft.RESTOCK) & (kind != ft.LEAVE))[:, None]
        there = (f.curve < ft.NOTHING) & stays
        worth, moved = f.worth[o["card"]], f.moved[o["card"]]
        # what the coins left could still pay: the next enhancements, another shelf, each of the other goods
        last_price = len(ft.PRICES) - 1
        next_ = np.minimum(r.price + (kind == ft.ENHANCE), last_price)
        cost1 = ft.PRICES[next_]
        cost2 = cost1 + ft.PRICES[np.minimum(next_ + 1, last_price)]
        gap = lambda c: clamp((left - c) / 300, -1, 1)
        q = self.option(join(
            hot(kind, 8), self.events[o["event"]], steps(left), gain, (left[:, None] >= f.curve) & there,
            clamp((left[:, None] - f.curve) / 300, -1, 1) * there, there,
            columns(cost / 500, worth / 3, more / 3, more * w / 3, sets.sum(-1) / 4), np.full((n, 2), (w / 2, w > 0), np.float32),
            columns(left >= cost1, gap(cost1), left >= cost2, gap(cost2), next_ == 0, next_ / last_price, left >= 100, left >= 200),
            hot(r.restocks - (kind == ft.RESTOCK), 3), more_then,
            columns(moved / 3, (moved - worth) / 3, most_then / 3, most_then * w / 5, others / ft.SWAPS),
            np.broadcast_to(steps(np.float32(w), ft.WEIGHTS), (n, len(ft.WEIGHTS) - 1))))
        page = f.page[o["card"]]
        q += self.leaves(join(ft.ways_to(few), clamp((few - f.few[0]) / 15, -2, 2), page, 2 * (page - f.page[0])))
        first = ft.GOODS + len(f.shelf)  # the row of the first card
        goods, cards = x[ft.GOODS:first], np.zeros((4, x.shape[1]), np.float32)  # cards by place, 0: none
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
        pair = self.pair_after(join(hot(after, 6), short / 45, gain[..., None], hot(then, 6), more_then[..., None],
                                    (then - after)[..., None]).reshape(n * 6, -1)).reshape(n, 6, -1)
        pair += self.pair_option(q)[:, None]
        pair += self.pair_concerto(x[ft.CONCERTOS])
        # what is told of the option, what of the state whatever is chosen, and what the option brings for certain: so much of what it
        # comes to in the end counts at once
        points, levels = self.at_once
        return (self.points(q)[:, 0] + self.all_points(x[0]) + worth + points * (moved - worth),
                self.levels(silu(pair.reshape(n * 6, -1))).reshape(n, 6) + self.all_levels(x[ft.CONCERTOS])[:, 0] + gain + levels * (more_then - gain))
