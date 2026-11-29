"""Exact NumPy public mechanics used by the frozen structured network."""
from __future__ import annotations

import numpy as np

from .features import KINDS, OPTIONS, PHASES, THRESHOLDS, _slices as S
from .vendor import stella_sim as sim


def part(x, key):
    return x[..., S[key]]


def hot(indices, width):
    return np.eye(width, dtype=np.float32)[indices]


class PublicProjector:
    def __init__(self):
        self.targets = np.arange(7, dtype=np.float32).reshape(1, 1, 1, 7, 1)
        self.levels = np.arange(1, 7, dtype=np.float32).reshape(1, 1, 1, 1, 6)
        self.prices = np.asarray(sim.PRICES, np.float32)
        self.drink_prices = np.asarray(list(sim.DRINK_PRICES) * 2, np.float32)
        self.role_cutoff = np.asarray((6, 5, 5), np.float32)
        self.role_multiplier = np.asarray((4, 3, 3), np.float32)
        self.bonus_probability = np.asarray([
            0 if g >= 5 else min(3 * (f + 1), 10) / 10
            for g in range(6) for f in range(4)], np.float32)
        route = []
        kinds = ("BATTLE", "CORE", "EXTRA", "EVENT", "DRAW", "SHOP")
        for node in range(len(sim.ROUTE) + 2):
            tail = sim.ROUTE[max(0, node - 1):]
            route.append([sum(row[0] == kind for row in tail) / 46 for kind in kinds]
                         + [next((j / 46 for j, row in enumerate(tail, 1) if row[0] == kind), 1.)
                            for kind in kinds])
        self.route_table = np.asarray(route, np.float32)
        outcomes = {oid: row[2][oid][1] for row in sim.EVENT_DATA.values() for oid in row[2]}
        branches = max(map(len, outcomes.values()))
        self.event_probability = np.zeros((len(OPTIONS), branches), np.float32)
        self.event_delta = np.zeros_like(self.event_probability)
        for i, oid in enumerate(OPTIONS):
            for j, (n, den, delta, _, _) in enumerate(outcomes[oid]):
                self.event_probability[i, j] = n / den
                self.event_delta[i, j] = delta
        self.main_flag = np.asarray(((1,), (0,), (0,)), np.float32)
        self.summary_scale = np.asarray((9, 54, 54, 54, 9, 54, 9, 6), np.float32)

    def weights(self, inventory):
        owned = inventory.sum((2, 3, 4))
        return self.role_multiplier * np.clip(30 * np.clip(self.role_cutoff - owned, 0, 4) - 10, 1, 100)

    def enhance(self, inventory, belief):
        eligible = self.levels < 6
        m = (inventory * eligible).sum((1, 2, 3, 4))
        u = (inventory * eligible * (self.targets > self.levels)).sum((1, 2, 3, 4))
        v = (inventory * eligible * ((self.targets - self.levels) >= 2)).sum((1, 2, 3, 4))
        p = (belief * self.bonus_probability).sum(-1)
        k = np.minimum(m, 3)

        def avoid(count):
            result = np.ones_like(m)
            for j in range(3):
                result = result * np.where(k > j, np.maximum(count - j, 0) / np.maximum(m - j, 1), 1)
            return result

        p0 = avoid(m - u)
        p2 = p * (1 - avoid(m - v))
        p1 = np.maximum(1 - p0 - p2, 0)
        return np.stack((p0, p1, p2, (1 - p0 + p2) / 2, p, m / 36, u / 36, v / 36), -1)

    def roots(self, rows):
        n = len(rows)
        inventory = part(rows, "inventory").reshape(n, 3, 2, 7, 6) * 9
        source = part(rows, "source")
        roles = np.concatenate((part(rows, "inventory").reshape(n, 3, 84),
            part(rows, "ordered_pools").reshape(n, 3, 24),
            part(rows, "original_histogram").reshape(n, 3, 14),
            part(rows, "inventory_summary").reshape(n, 3, 16),
            np.broadcast_to(self.main_flag, (n, 3, 1)), source[:, 8:11, None]), -1)
        weights = self.weights(inventory)
        owned = inventory.sum((2, 3, 4)) / 12
        eligible = (inventory * (self.levels < 6)).sum((2, 3, 4)) / 12
        deficit = (inventory * np.maximum(self.targets - self.levels, 0)).sum((2, 3, 4)) / 72
        saturated = inventory[:, :, :, :, -1].sum((2, 3)) / 12
        mechanism = np.concatenate((self.enhance(inventory, part(rows, "event_posterior")),
            weights / 400, weights.sum(-1, keepdims=True) / 1000, owned, eligible, deficit, saturated,
            (part(rows, "wallet")[:, :1] < 0).astype(np.float32)), -1)
        node = np.rint(part(rows, "position")[:, 0] * 46).astype(np.intp)
        global_ = np.concatenate((part(rows, "event_posterior"),
            part(rows, "coin_posterior").reshape(n, 24, 2).sum(-1),
            part(rows, "phase"), part(rows, "position"), part(rows, "return_phase"),
            part(rows, "wallet"), part(rows, "new_history"), source[:, :7], source[:, 11:15],
            part(rows, "seen_events"), part(rows, "event_id"), part(rows, "event_options"),
            part(rows, "event_history")[:, :1], part(rows, "objective"), part(rows, "affordability"),
            self.route_table[np.clip(node, 0, len(self.route_table) - 1)], mechanism), -1)
        return roles, global_, inventory

    def actions(self, rows, roles, inventory):
        n = len(rows)
        idx = np.arange(n)
        kind, numbers, card = (part(rows, name) for name in ("action_kind", "action_numbers", "selected_offer"))
        select = kind[:, KINDS.index("SELECT")] > 0
        new = (card[:, 1] > 0) & select
        selected = card[:, 2:5].argmax(-1)
        quality = card[:, 5:7].argmax(-1)
        target = card[:, 7:14].argmax(-1)
        old = card[:, 14:21].argmax(-1)
        level = card[:, 21:28].argmax(-1)
        before = roles[0, selected]
        role_inv = before[:, :84].reshape(n, 2, 7, 6)
        add = hot(quality * 42 + target * 6 + np.maximum(level - 1, 0), 84) * select[:, None] / 9
        remove = hot(quality * 42 + target * 6 + np.maximum(old - 1, 0), 84) * (select & ~new)[:, None] / 9
        delta = add - remove
        post_role_inv = role_inv + delta.reshape(n, 2, 7, 6)
        post_inv = inventory + hot(selected, 3)[:, :, None, None, None] * delta.reshape(n, 1, 2, 7, 6) * 9
        pools = before[:, 84:108].reshape(n, 12, 2).copy()
        offset = quality * 3
        pool_count = np.rint((pools[:, :, 1] * np.where(np.arange(12)[None, :] < 3,
            (quality == 0)[:, None], (quality == 1)[:, None])).sum(-1)).astype(np.intp)
        remove_index = offset + np.rint(card[:, 28] * 9).astype(np.intp) - 1
        last_index = np.clip(offset + pool_count - 1, 0, 11)
        replacement = pools[idx, last_index].copy()
        safe_remove = np.clip(remove_index, 0, 11)
        pools[idx, safe_remove] = np.where(new[:, None], replacement, pools[idx, safe_remove])
        pools[idx, last_index] = np.where(new[:, None], 0, pools[idx, last_index])
        counts = post_role_inv * 9
        target_axis, level_axis = self.targets.reshape(1, 1, 7, 1), self.levels.reshape(1, 1, 1, 6)
        summary = np.stack((counts.sum((2, 3)), (counts * level_axis).sum((2, 3)),
            (counts * np.minimum(target_axis, level_axis)).sum((2, 3)),
            (counts * np.maximum(target_axis - level_axis, 0)).sum((2, 3)),
            (counts * (target_axis > level_axis)).sum((2, 3))), -1)
        pool_sum = np.stack((pools[:, :3, 0].sum(-1) * 6, pools[:, 3:, 0].sum(-1) * 6), -1)
        pool_count = np.stack((pools[:, :3, 1].sum(-1), pools[:, 3:, 1].sum(-1)), -1)
        summary = np.concatenate((summary, pool_sum[:, :, None], pool_count[:, :, None],
            (pool_sum / np.maximum(pool_count, 1))[:, :, None]), -1) / self.summary_scale
        after = np.concatenate((post_role_inv.reshape(n, -1), pools.reshape(n, -1), before[:, 108:122],
            summary.reshape(n, -1), before[:, 138:139], np.zeros((n, 1), np.float32)), -1) * select[:, None]
        semantic = np.concatenate((kind, numbers[:, (0, 1, 3, 4, 5)], card[:, :28], card[:, 29:],
            part(rows, "action_option"), part(rows, "event_expectation")), -1)
        derived = self.resources(rows, post_inv, select, new, selected, old, level)
        source, position, returns = (part(rows, name) for name in ("source", "position", "return_phase"))
        node_end = np.rint(position[:, 0] * 46) > len(sim.ROUTE)
        terminal = select & ((source[:, 13] > 0) | ((source[:, 11] > 0) & node_end))
        terminal |= (kind[:, KINDS.index("LEAVE")] > 0) & ((returns[:, 2] > 0) | ((returns[:, 0] > 0) & node_end))
        terminal |= (kind[:, KINDS.index("ADVANCE")] > 0) & node_end
        return semantic, after, derived, selected, select, numbers[:, 5] * 6, terminal

    def resources(self, rows, post_inv, select, new, selected, old, level):
        n = len(rows)
        kind, numbers, wallet = (part(rows, name) for name in ("action_kind", "action_numbers", "wallet"))
        coins = wallet[:, 0] * 2000
        buy = kind[:, KINDS.index("BUY")] > 0
        enhance = kind[:, KINDS.index("ENHANCE")] > 0
        restock = kind[:, KINDS.index("RESTOCK")] > 0
        leave = kind[:, KINDS.index("LEAVE")] > 0
        paid = np.rint(wallet[:, 3] * 6).astype(np.intp)
        free = wallet[:, 2] > 0
        rest = np.rint(wallet[:, 10] * 2)
        paid = np.where(enhance & ~free, np.minimum(paid + 1, 6), paid)
        free = free & ~enhance
        stock = np.rint(wallet[:, 4:10] * 8)
        slot = (np.rint(numbers[:, 3] * 2).astype(np.intp) - 1) * 3 + np.rint(numbers[:, 2] * 9).astype(np.intp) - 1
        stock = (stock - hot(np.clip(slot, 0, 5), 6) * buy[:, None]) * (~restock)[:, None]
        rest = rest - restock
        masked = np.where(stock > 0, self.drink_prices, np.float32(np.inf))
        cheapest, choice = masked.min(-1), masked.argmin(-1)
        second = np.where(stock - hot(choice, 6) > 0, self.drink_prices, np.float32(np.inf)).min(-1)
        eligible = post_inv[:, :, :, :, :5].sum((1, 2, 3, 4)) > 0
        cost = np.where(free, np.float32(0), self.prices[paid])
        next_cost = self.prices[np.where(free, paid, np.minimum(paid + 1, 6))]
        cost = np.where(eligible, cost, np.float32(np.inf))
        bills = np.stack((cost, masked[:, :3].min(-1), masked[:, 3:].min(-1),
            np.where(rest > 0, np.float32(100), np.float32(np.inf))), 1)
        combos = np.stack((cost + cheapest, cheapest + second, cost + next_cost), 1)
        source, phase = part(rows, "source"), part(rows, "phase")
        in_shop = ((phase[:, PHASES.index("SHOP")] > 0) | (source[:, 12] > 0)) & ~leave
        bills = np.where(in_shop[:, None], bills, np.float32(np.inf))
        combos = np.where(in_shop[:, None], combos, np.float32(np.inf))
        event = (kind[:, KINDS.index("EVENT_OPTION")] + kind[:, KINDS.index("SKIP_EVENT")]) > 0
        option = part(rows, "action_option").argmax(-1)
        probability = self.event_probability[option]
        deltas = self.event_delta[option]
        one = np.zeros_like(probability)
        one[:, 0] = 1
        probability = np.where(event[:, None], probability, one)
        wallets = np.where(event[:, None], coins[:, None] + deltas, numbers[:, 1:2] * 2000)
        threshold = np.stack(((wallets[:, :, None] >= THRESHOLDS).astype(np.float32),
            np.clip((wallets[:, :, None] - THRESHOLDS) / 500, -3, 3)), -1)
        threshold = (probability[:, :, None, None] * threshold).sum(1).reshape(n, -1)
        valid, combo_valid = np.isfinite(bills), np.isfinite(combos)
        ledger_b = np.stack((np.broadcast_to(valid[:, None, :], (n, probability.shape[1], 4)).astype(np.float32),
            (wallets[:, :, None] >= bills[:, None, :]).astype(np.float32),
            np.clip((wallets[:, :, None] - bills[:, None, :]) / 500, -3, 3) * valid[:, None, :]), -1)
        ledger_c = np.stack(((wallets[:, :, None] >= combos[:, None, :]).astype(np.float32),
            np.clip((wallets[:, :, None] - combos[:, None, :]) / 500, -3, 3) * combo_valid[:, None, :]), -1)
        ledger = np.concatenate(((probability[:, :, None, None] * ledger_b).sum(1).reshape(n, -1),
            (probability[:, :, None, None] * ledger_c).sum(1).reshape(n, -1),
            paid[:, None].astype(np.float32) / 6, free[:, None].astype(np.float32)), -1)
        history = part(rows, "new_history")
        h = history[:, 2] * 10 + (new & (level == 3))
        p, q = history[:, 0], history[:, 1] * (h < 10)
        owned, weights = post_inv.sum((2, 3, 4)), self.weights(post_inv)
        idx = np.arange(n)
        own = post_inv[idx, selected]
        eligible_count = own[:, :, :, :5].sum((1, 2, 3))
        rare_count, common_count = own[:, 0, :, :5].sum((1, 2)), own[:, 1, :, :5].sum((1, 2))
        count = owned[idx, selected]
        cutoff = np.where(selected == 0, 6, 5)
        quota = np.where(count <= 1, 0, np.where(count <= 3, .5, np.where(count < cutoff, .75, 1))).astype(np.float32)
        local = np.stack((new.astype(np.float32), count / 12, eligible_count / 12, rare_count / 3, common_count / 9,
            ((old < 6) & (level == 6)).astype(np.float32)), -1) * select[:, None]
        local = np.concatenate((local, h[:, None] / 10, p[:, None], q[:, None],
            (weights[idx, selected] / 400 * select)[:, None], weights.sum(-1, keepdims=True) / 1000,
            (quota * select)[:, None]), -1)
        return np.concatenate((threshold, ledger, local, self.enhance(post_inv, part(rows, "event_posterior"))), -1)
