"""Live potential holdings and their projection into the simulator."""
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace

from .name_matching import clean_name, identity_key, is_anonymous_non_target
from .pool_identity import IdentityPools


class PotentialObservationIncomplete(RuntimeError):
    """The current card frame needs another OCR read before any state update."""

    def __init__(self, message, *, reason="potential_observation_incomplete"):
        super().__init__(message)
        self.reason = reason


def _key(item):
    return item["role"], item["identity"]


def _pool_index(role, quality):
    return 2 * (role - 1) + quality - 1


@dataclass(frozen=True, slots=True)
class HeldPotential:
    bucket: tuple[int, int, int, int]
    tentative_title: str | None = None

    @property
    def level(self):
        return self.bucket[3]

    @classmethod
    def from_card(cls, item, level, tentative_title=None):
        return cls((item["role"], item["quality"], item["target_level"], level), tentative_title)


@dataclass(slots=True)
class PotentialHoldings:
    pools: IdentityPools
    _held: dict[tuple[int, int | str], HeldPotential] = field(default_factory=dict)
    _anonymous_remainder: tuple = ()
    inferred_groups: frozenset[tuple[int, str]] = frozenset()

    def level(self, key):
        held = self._held.get(key)
        return held.level if held is not None else 0

    def levels(self):
        return {key: held.level for key, held in self._held.items()}

    def tentative_titles(self):
        return {key: held.tentative_title for key, held in self._held.items() if held.tentative_title is not None}

    def load_bag(self, rows, lookup, *, inspected):
        anonymous = Counter()
        for row in rows:
            if row["rarity_class"] == "core" or row["level"] <= 0:
                continue
            identity = identity_key(row)
            if identity is None:
                raise PotentialObservationIncomplete("初始持有潜能身份未确认")
            role, level = row["role"], row["level"]
            quality = 1 if row["rarity_class"] == "rare" else 2
            self.pools.remove(_pool_index(role, quality), identity)
            if is_anonymous_non_target(row):
                held = HeldPotential((role, quality, 0, level))
                # One copy has a slot. Any other observed copies only have a bucket.
                anonymous[held.bucket] += row.get("count", 1) - 1
            else:
                held = HeldPotential.from_card(lookup(identity, row), level)
            self._held[role, identity] = held
        self._anonymous_remainder = tuple(anonymous.items())
        if inspected and self._held:
            # A bag establishes holdings without revealing the preceding draw order.
            self.pools.forget_order()

    def projection(self):
        counts = Counter(held.bucket for held in self._held.values())
        counts.update(dict(self._anonymous_remainder))
        return dict(H=tuple((*key, n) for key, n in sorted(counts.items()) if n), pools=self.pools.projection())

    def observe_offer(self, potentials, items):
        """Stage pool orders and identity corrections for one accepted frame."""
        observed = replace(self, pools=self.pools.copy(), _held=self._held.copy())
        transfers = []
        groups = defaultdict(list)
        inferred = defaultdict(list)
        try:
            for item in items:
                previous = item.get("identity_reassigned_from")
                if previous is not None and _key(item) not in observed._held:
                    transfers.append((observed._transfer(item, previous), item))
            for potential, item in zip(potentials, items):
                key = _key(item)
                if observed.level(key) != int(potential.old_level):
                    raise PotentialObservationIncomplete("候选新旧或等级与该潜能的已确认持有不一致")
                tentative = item.get("identity_runtime_status") == "inferred"
                if potential.old_level == 0:
                    pool = _pool_index(item["role"], item["quality"])
                    groups[pool].append(item["identity"])
                    inferred[pool].append(tentative)
                elif not tentative:
                    held = observed._held[key]
                    if held.tentative_title is not None:
                        observed._held[key] = replace(held, tentative_title=None)
            if not observed.pools.available:
                raise PotentialObservationIncomplete("完整潜能身份目录未确认")
            for (_, previous), item in transfers:
                pool = _pool_index(item["role"], item["quality"])
                observed.pools.reassign_held(pool, item["identity"], previous)
            observed.pools.observe(groups, inferred=inferred)
        except ValueError as error:
            raise PotentialObservationIncomplete(str(error)) from error
        return observed, tuple(before for before, _ in transfers)

    def _transfer(self, item, previous):
        role, identity = _key(item)
        before = role, previous
        held = self._held.get(before)
        if held is None or held.tentative_title is None:
            raise PotentialObservationIncomplete("待纠正的潜能持有记录已变化")
        del self._held[before]
        self._held[role, identity] = HeldPotential.from_card(item, held.level)
        return before

    def take(self, item, potential):
        """Record the new level after the game confirms leaving the offer."""
        role, identity = _key(item)
        new_copy = potential.old_level == 0
        if new_copy:
            self.pools.remove(_pool_index(role, item["quality"]), identity)
        title = None
        if item.get("identity_runtime_status") == "inferred":
            self.inferred_groups |= {(role, item["rarity_class"])}
            if new_copy and item.get("provisional"):
                title = clean_name(potential.name)
            elif not new_copy:
                title = self._held[role, identity].tentative_title
        self._held[role, identity] = HeldPotential.from_card(item, int(potential.new_level), title)
