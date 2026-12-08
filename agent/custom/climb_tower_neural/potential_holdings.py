            if is_anonymous_non_target(row):
                held = HeldPotential((role, quality, 0, level))
                # One copy has a slot. Any other observed copies only have a bucket.
                anonymous[held.bucket] += row.get("count", 1) - 1
            else:
                held = HeldPotential.from_card(lookup(identity, row), level)
            self._held[role, identity] = held
        self._anonymous_remainder = tuple(anonymous.items())
        counts = Counter(held.bucket for held in self._held.values())
        counts.update(dict(self._anonymous_remainder))
