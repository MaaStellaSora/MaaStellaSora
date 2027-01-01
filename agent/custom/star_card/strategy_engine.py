"""命运星牌局纯决策引擎（无 MaaFramework 依赖，可独立单元测试）。"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

TARGET_CORE_TIERS = {"tier1_mult", "tier1_chip", "tier2_core", "tier3_endgame"}
NON_TARGET_TIERS = {"other", "steady_floor", "element_keyword"}
TRANSITION_CARD_TIERS = {"transition_preferred", "steady_floor"}
ALLOWED_CARD_TIERS = {
    "tier1_mult",
    "tier1_chip",
    "tier2_core",
    "tier3_endgame",
    "transition_element",
    "transition_preferred",
    "steady_floor",
}


def resolve_mode(enable_auto_restart: bool | str) -> str:
    """根据开关或模式字符串决定运行模式：True/'high_score'/'score_attack' -> 'score_attack'，否则 'clear'。"""
    if isinstance(enable_auto_restart, str):
        return "score_attack" if enable_auto_restart.strip().lower() in {"high_score", "score_attack", "true", "yes"} else "clear"
    return "score_attack" if enable_auto_restart else "clear"


@dataclass
class EquippedCard:
    slot_idx: int
    name: str
    level: int = 1
    expired: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EquippedCard":
        return cls(
            slot_idx=int(data.get("slot_idx", 0)),
            name=str(data.get("name", "")),
            level=int(data.get("level", 1)),
            expired=bool(data.get("expired", False)),
        )


@dataclass
class ShopCard:
    name: str
    has_arrow: bool = False
    box: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShopCard":
        raw_box = data.get("box")
        box = [int(v) for v in raw_box] if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4 else None
        return cls(
            name=str(data.get("name", "")),
            has_arrow=bool(data.get("has_arrow", False)),
            box=box,
        )


@dataclass
class GameState:
    mode: str  # "high_score" | "score_attack" | "clear"
    element: str
    round_num: int
    total_rounds: int
    chips: int
    max_slots: int
    equipped_cards: list[EquippedCard] = field(default_factory=list)
    shop_cards: list[ShopCard] = field(default_factory=list)
    refresh_left: int = 0
    refresh_cost: int = 20
    upgrade_costs: dict[str, int] = field(default_factory=dict)
    same_view_picks: int = 0
    refreshes_used: int = 0
    run_id: str = ""
    stage_name: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "element": self.element,
            "round_num": int(self.round_num),
            "total_rounds": int(self.total_rounds),
            "chips": int(self.chips),
            "max_slots": int(self.max_slots),
            "equipped_cards": [c.to_dict() for c in self.equipped_cards],
            "shop_cards": [c.to_dict() for c in self.shop_cards],
            "refresh_left": int(self.refresh_left),
            "refresh_cost": int(self.refresh_cost),
            "upgrade_costs": {str(k): int(v) for k, v in (self.upgrade_costs or {}).items()},
            "same_view_picks": int(self.same_view_picks),
            "refreshes_used": int(self.refreshes_used),
            "run_id": self.run_id,
            "stage_name": self.stage_name,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GameState":
        return cls(
            mode=str(data.get("mode", "high_score")),
            element=str(data.get("element", "fire")),
            round_num=int(data.get("round_num", 1)),
            total_rounds=int(data.get("total_rounds", 10)),
            chips=int(data.get("chips", 0)),
            max_slots=int(data.get("max_slots", 3)),
            equipped_cards=[EquippedCard.from_dict(c) for c in (data.get("equipped_cards") or [])],
            shop_cards=[ShopCard.from_dict(c) for c in (data.get("shop_cards") or [])],
            refresh_left=int(data.get("refresh_left", 0)),
            refresh_cost=int(data.get("refresh_cost", 20)),
            upgrade_costs={str(k): int(v) for k, v in (data.get("upgrade_costs") or {}).items()},
            same_view_picks=int(data.get("same_view_picks", 0)),
            refreshes_used=int(data.get("refreshes_used", 0)),
            run_id=str(data.get("run_id", "")),
            stage_name=str(data.get("stage_name", "")),
        )


@dataclass
class Decision:
    action: str  # "restart" | "sell_expired" | "buy_upgrade" | "pick_card" | "replace_card" | "refresh" | "start_round"
    target: Any = None
    delete_slot_idx: int | None = None
    reason: str = ""
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target": self.target,
            "delete_slot_idx": self.delete_slot_idx,
            "reason": self.reason,
            "scores": {str(k): round(float(v), 2) for k, v in self.scores.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Decision":
        del_idx = data.get("delete_slot_idx")
        return cls(
            action=str(data.get("action", "start_round")),
            target=data.get("target"),
            delete_slot_idx=int(del_idx) if del_idx is not None else None,
            reason=str(data.get("reason", "")),
            scores={str(k): float(v) for k, v in (data.get("scores") or {}).items()},
        )


def mode_display_name(mode: str) -> str:
    return "凹分模式" if mode == "score_attack" else "通关模式"


def phase_display_name(phase: str) -> str:
    return {"early": "前期", "mid": "中期", "late": "后期"}.get(phase, phase)


def resolve_element(config: dict[str, Any], stage_name: str | None = None) -> str:
    meta = config.get("meta", {}) or {}
    default_el = str(meta.get("active_element", "fire") or "fire")
    stage_map: dict[str, str] = meta.get("stage_element_map", {}) or {}
    if stage_name:
        cleaned = stage_name.strip()
        if cleaned in stage_map:
            return str(stage_map[cleaned])
        for key, el in stage_map.items():
            if key and (key in cleaned or cleaned in key):
                return str(el)
    return default_el


def get_element_pool(config: dict[str, Any], element: str) -> dict[str, Any]:
    pools = config.get("element_pools", {}) or {}
    if element in pools:
        return pools[element] or {}
    if "fire" in pools:
        return pools["fire"] or {}
    return {}


def compute_round_phase(remaining_rounds: int | None, total_rounds: int) -> tuple[int, str]:
    """根据剩余回合与总回合数计算当前第几回合及所处阶段(early/mid/late)。"""
    total = max(1, int(total_rounds or 10))
    if remaining_rounds is None:
        return 1, "early"
    current_round = max(1, min(total, total - int(remaining_rounds) + 1))
    progress = current_round / total
    if progress <= (1.0 / 3.0) + 1e-6:
        phase = "early"
    elif progress <= (2.0 / 3.0) + 1e-6:
        phase = "mid"
    else:
        phase = "late"
    return current_round, phase


def _matches_any(name: str, names: list[str] | None) -> bool:
    if not name or not names:
        return False
    return any(target and (target in name or name in target) for target in names)


def classify_card(name: str, pool: dict[str, Any], neutral: dict[str, Any]) -> str:
    """将星命牌归类到对应层级/定位。"""
    cleaned = re.sub(r"\s+", "", name or "")
    if not cleaned:
        return "other"

    if _matches_any(cleaned, pool.get("tier1_mult")):
        return "tier1_mult"
    if _matches_any(cleaned, pool.get("tier1_chip")):
        return "tier1_chip"
    if _matches_any(cleaned, pool.get("tier2_core")):
        return "tier2_core"
    if _matches_any(cleaned, pool.get("tier3_endgame")):
        return "tier3_endgame"
    if _matches_any(cleaned, pool.get("transition_element")):
        return "transition_element"
    if _matches_any(cleaned, neutral.get("transition_preferred")):
        return "transition_preferred"
    if _matches_any(cleaned, neutral.get("steady_floor")):
        return "steady_floor"
    if any(kw and kw in cleaned for kw in (pool.get("element_keywords") or [])):
        return "element_keyword"
    return "other"


def _get_tier_level(equipped_levels: dict[str, int], names: list[str] | None) -> int:
    if not names:
        return 0
    best = 0
    for card_name, lv in equipped_levels.items():
        if _matches_any(card_name, names):
            best = max(best, int(lv))
    return best


def score_candidate_card(
    name: str,
    has_arrow: bool,
    mode: str,
    phase: str,
    config: dict[str, Any],
    element: str,
    equipped_levels: dict[str, int],
    has_empty_slot: bool,
) -> tuple[int, str, str]:
    """返回 (评分, 分类tier, 决策原因)。"""
    pool = get_element_pool(config, element)
    neutral = config.get("neutral_cards", {}) or {}
    tier = classify_card(name, pool, neutral)
    mode_cfg = (config.get("modes", {}) or {}).get(mode, {}) or {}
    target_lv = int(pool.get("tier1_target_level", 8))
    arrow_bonus = int(mode_cfg.get("upgrade_arrow_bonus", 30))

    reason_parts: list[str] = [f"定位={tier}"]
    # 通用协同加权与保底工具牌降权（适用于双模式）
    refresh_guarantee_cards = {"必至之炎", "必临之渊", "必循之风", "必溯之源"}
    endgame_mult_cards = {"余烬复燃", "源泉复涌", "风息再起"}
    core_engine_cards = {"星火", "火上浇油", "涟漪", "推波助澜", "气流", "捕风捉影"}

    cleaned_name = re.sub(r"\s+", "", name or "")
    eq_lv = _get_tier_level(equipped_levels, [cleaned_name]) if cleaned_name else 0
    is_owned_guarantee = cleaned_name in refresh_guarantee_cards and eq_lv >= 1

    if mode == "score_attack":
        phase_scores = ((mode_cfg.get("phase_card_scores", {}) or {}).get(phase, {}) or {})
        tier1_mult_lv = _get_tier_level(equipped_levels, pool.get("tier1_mult"))
        tier1_chip_lv = _get_tier_level(equipped_levels, pool.get("tier1_chip"))

        if tier == "tier1_mult":
            if phase == "early":
                score = int(phase_scores.get("tier1_mult", 120))
                reason_parts.append("前期优先1级倍率核心")
            elif tier1_mult_lv < target_lv:
                score = int(phase_scores.get("tier1_mult_unmaxed", 130 if phase == "mid" else 95))
                reason_parts.append(f"1级倍率Lv.{tier1_mult_lv}<{target_lv}优先追级")
            else:
                score = int(phase_scores.get("tier1_maxed", 35))
                reason_parts.append(f"1级倍率已满Lv.{target_lv}")
        elif tier == "tier1_chip":
            if phase == "early":
                score = int(phase_scores.get("tier1_chip", 105))
                reason_parts.append("前期优先1级筹码核心")
            elif tier1_chip_lv < target_lv:
                score = int(phase_scores.get("tier1_chip_unmaxed", 120 if phase == "mid" else 90))
                reason_parts.append(f"1级筹码Lv.{tier1_chip_lv}<{target_lv}优先追级")
            else:
                score = int(phase_scores.get("tier1_maxed", 35))
                reason_parts.append(f"1级筹码已满Lv.{target_lv}")
        elif tier == "transition_element":
            if phase == "mid" and has_empty_slot:
                score = int(phase_scores.get("transition_element_if_empty", 75))
                reason_parts.append("中期空槽过渡打工")
            else:
                score = int(phase_scores.get("transition_element", 50))
                reason_parts.append("属性过渡牌")
        else:
            score = int(phase_scores.get(tier, phase_scores.get("other", 25)))
            if tier == "tier3_endgame" and phase == "late":
                reason_parts.append("后期终局爆发核心")
            elif tier == "tier2_core" and phase in {"mid", "late"}:
                reason_parts.append("中后期2级核心")
            elif tier == "transition_preferred" and phase == "early":
                reason_parts.append("前期优质中立过渡")

        if is_owned_guarantee:
            score -= 45
            reason_parts.append("保底工具牌已持有降权-45")
        if cleaned_name in endgame_mult_cards and phase in {"mid", "late"}:
            score += 15
            reason_parts.append("终局乘算+15")
        if cleaned_name in core_engine_cards and eq_lv == 0:
            score += 15
            reason_parts.append("首张引擎核心+15")

        # 已满目标等级的 1 级核心或已持有保底工具牌不再吃升级加分
        is_maxed_tier1 = (tier == "tier1_mult" and tier1_mult_lv >= target_lv) or (
            tier == "tier1_chip" and tier1_chip_lv >= target_lv
        )
        if has_arrow and not is_maxed_tier1 and not is_owned_guarantee:
            score += arrow_bonus
            reason_parts.append(f"可升级+{arrow_bonus}")
    else:
        phase_table = (mode_cfg.get("phase_card_scores") or {}).get(phase)
        if isinstance(phase_table, dict) and phase_table:
            tier1_mult_lv = _get_tier_level(equipped_levels, pool.get("tier1_mult"))
            tier1_chip_lv = _get_tier_level(equipped_levels, pool.get("tier1_chip"))
            if tier == "tier1_mult":
                if phase == "early":
                    score = int(phase_table.get("tier1_mult", 125))
                elif tier1_mult_lv < target_lv:
                    score = int(phase_table.get("tier1_mult_unmaxed", phase_table.get("tier1_mult", 125)))
                else:
                    score = int(phase_table.get("tier1_maxed", 40))
            elif tier == "tier1_chip":
                if phase == "early":
                    score = int(phase_table.get("tier1_chip", 120))
                elif tier1_chip_lv < target_lv:
                    score = int(phase_table.get("tier1_chip_unmaxed", phase_table.get("tier1_chip", 125)))
                else:
                    score = int(phase_table.get("tier1_maxed", 40))
            elif tier == "transition_element" and phase == "mid" and has_empty_slot:
                score = int(phase_table.get("transition_element_if_empty", phase_table.get("transition_element", 70)))
            else:
                score = int(phase_table.get(tier, phase_table.get("other", 40)))
            reason_parts.append(f"通关模式阶段({phase})评分")
            if is_owned_guarantee:
                score -= 45
                reason_parts.append("保底工具牌已持有降权-45")
            if cleaned_name in endgame_mult_cards and phase in {"mid", "late"}:
                score += 15
                reason_parts.append("终局乘算+15")
            if cleaned_name in core_engine_cards and eq_lv == 0:
                score += 15
                reason_parts.append("首张引擎核心+15")
            is_maxed_tier1 = (tier == "tier1_mult" and tier1_mult_lv >= target_lv) or (
                tier == "tier1_chip" and tier1_chip_lv >= target_lv
            )
            if has_arrow and not is_maxed_tier1 and not is_owned_guarantee:
                score += arrow_bonus
                reason_parts.append(f"可升级+{arrow_bonus}")
        else:
            scores = mode_cfg.get("card_scores", {}) or {}
            score = int(scores.get(tier, scores.get("other", 40)))
            reason_parts.append("通关模式稳健评分")
            if has_arrow:
                score += arrow_bonus
                reason_parts.append(f"可升级+{arrow_bonus}")

    return score, tier, "，".join(reason_parts)


def choose_card_to_delete(
    new_card_tier: str,
    equipped_slots: list[dict[str, Any]],
    config: dict[str, Any],
    element: str,
    mode: str,
    new_card_score: int | None = None,
    phase: str = "mid",
) -> tuple[int | None, str]:
    """底部槽位已满且出现高阶目标牌或更高价值新牌时，选择可删除的过渡/低分牌。"""
    mode_cfg = (config.get("modes", {}) or {}).get(mode, {}) or {}
    sell_policy = mode_cfg.get("sell_policy", {}) or {}
    if not sell_policy.get("enabled", True):
        return None, ""
    trigger_tiers = set(sell_policy.get("trigger_new_card_tiers") or [])
    pool = get_element_pool(config, element)
    neutral = config.get("neutral_cards", {}) or {}
    max_trans_lv = int(sell_policy.get("max_sell_transition_level", 4))
    delete_priority: list[str] = neutral.get("delete_priority") or [
        "命运捕手",
        "__NON_TARGET__",
        "火焰大亨",
    ]

    # Path 1: 命中高阶目标牌时的固定优先级删除
    if new_card_tier in trigger_tiers:
        for rule in delete_priority:
            candidates: list[dict[str, Any]] = []
            for slot in equipped_slots:
                name = str(slot.get("name", "")).strip()
                level = int(slot.get("level", 1) or 1)
                tier = classify_card(name, pool, neutral)
                if rule == "__NON_TARGET__":
                    if tier in NON_TARGET_TIERS:
                        candidates.append(slot)
                elif rule in name or name in rule:
                    if tier in TARGET_CORE_TIERS:
                        continue
                    if level <= max_trans_lv:
                        candidates.append(slot)

            if candidates:
                candidates.sort(key=lambda item: int(item.get("level", 1) or 1))
                chosen = candidates[0]
                return (
                    int(chosen["slot_idx"]),
                    f"命中删除规则[{rule}]，删除槽位{int(chosen['slot_idx']) + 1}「{chosen['name']}」(Lv.{chosen.get('level', 1)})给{new_card_tier}腾位",
                )

    # Path 2: 通用高价值替换（不替换核心牌）
    if new_card_score is not None:
        min_gap = int(sell_policy.get("min_replace_score_gap", 15))
        replaceable: list[tuple[int, dict[str, Any]]] = []
        for slot in equipped_slots:
            name = str(slot.get("name", "")).strip()
            tier = classify_card(name, pool, neutral)
            if tier in TARGET_CORE_TIERS:
                continue
            eq_score, _, _ = score_candidate_card(
                name=name,
                has_arrow=False,
                mode=mode,
                phase=phase,
                config=config,
                element=element,
                equipped_levels={},
                has_empty_slot=False,
            )
            replaceable.append((eq_score, slot))
        if replaceable:
            replaceable.sort(key=lambda item: (item[0], int(item[1].get("level", 1) or 1)))
            lowest_score, lowest_slot = replaceable[0]
            if int(new_card_score) - lowest_score >= min_gap:
                return (
                    int(lowest_slot["slot_idx"]),
                    f"高价值替换：新牌({new_card_score})优于槽位{int(lowest_slot['slot_idx']) + 1}「{lowest_slot['name']}」({lowest_score})，卖出腾位",
                )

    return None, ""


def _estimate_refresh_budget(refresh_left: int, refresh_cost: int, reserve: int = 0) -> int:
    """估算本回合用完剩余刷新次数（阶梯费 20->50->100->150->...）所需的最低筹码预算。"""
    count = min(max(0, int(refresh_left or 0)), 8)
    cost = max(20, int(refresh_cost or 20))
    total = 0
    for _ in range(count):
        total += cost
        cost = 50 if cost < 50 else cost + 50
    return total + max(0, int(reserve or 0))


def choose_upgrade_to_buy(
    entries: list[dict[str, Any]],
    chips: int,
    mode: str,
    phase: str,
    remaining_rounds: int | None,
    unlocked_slots: int,
    config: dict[str, Any],
    refresh_budget: int = 0,
) -> tuple[dict[str, Any] | None, str]:
    """根据双模式、阶段与槽位经济规划选择本轮要购买的左侧升级。"""
    if not entries:
        return None, "无可识别升级项"

    by_kind: dict[str, dict[str, Any]] = {}
    for e in entries:
        kind = e.get("kind")
        if kind and kind not in by_kind:
            by_kind[kind] = e

    mode_cfg = (config.get("modes", {}) or {}).get(mode, {}) or {}
    eco = mode_cfg.get("economy", {}) or {}
    reserve = int(eco.get("min_chip_reserve", 50))
    priority_deal_max = int(eco.get("priority_deal_max_cost", 500))

    if mode == "score_attack":
        early_refresh_max = int(eco.get("early_refresh_max_cost", 1000))
        early_slot_target = int(eco.get("early_open_slot_target", 4))
        mid_slot_target = int(eco.get("mid_open_slot_target", 6))
        save_rounds_lte = int(eco.get("save_for_slot6_remaining_rounds_lte", 4))
        block_deal = bool(eco.get("block_deal_upgrade_when_saving_slot", True))

        slot_entry = by_kind.get("slot")
        deal_entry = by_kind.get("deal")
        refresh_entry = by_kind.get("refresh")

        # 关键避坑：倒数 3~4 回合未开出第 6 槽时，保护开槽资金，禁止盲目点发牌次数+1
        saving_for_slot = (
            block_deal
            and remaining_rounds is not None
            and remaining_rounds <= save_rounds_lte
            and unlocked_slots < mid_slot_target
        )
        deal_blocked_reason = ""
        if saving_for_slot and deal_entry and slot_entry:
            if chips < int(slot_entry["cost"]) + int(deal_entry["cost"]) + reserve:
                deal_blocked_reason = (
                    f"倒数{remaining_rounds}回合尚未开出第{mid_slot_target}槽"
                    f"（当前{unlocked_slots}槽，开槽需{slot_entry['cost']}），禁止购买发牌次数消耗资金"
                )
        elif saving_for_slot and deal_entry and not slot_entry:
            deal_blocked_reason = ""

        def can_afford(entry: dict[str, Any] | None, max_cost: int = 999999) -> bool:
            if not entry:
                return False
            cost = int(entry["cost"])
            return cost <= max_cost and chips >= cost + reserve

        if phase == "early":
            if can_afford(refresh_entry, min(early_refresh_max, 100)):
                return refresh_entry, "前期优先购买低价刷新次数搜寻1级核心"
            if not deal_blocked_reason and can_afford(deal_entry, priority_deal_max):
                return deal_entry, "前期优先购买低价发牌次数+1，翻倍每回合收益"
            if can_afford(refresh_entry, early_refresh_max):
                return refresh_entry, "前期优先拉高刷新次数搜寻1级核心"
            if unlocked_slots < early_slot_target and can_afford(slot_entry):
                return slot_entry, f"前期资金充足，开启第{unlocked_slots + 1}槽位"
            if not deal_blocked_reason and can_afford(deal_entry) and (
                not slot_entry
                or chips >= int(slot_entry["cost"]) + int(deal_entry["cost"]) + reserve
            ):
                return deal_entry, "前期资金宽裕，顺手提升发牌次数"
            return None, "前期留存刷新筹码，本轮暂不升级"

        if phase == "mid":
            if not deal_blocked_reason and can_afford(deal_entry, priority_deal_max):
                return deal_entry, "中期优先补齐低价发牌次数+1，翻倍收益"
            if unlocked_slots < mid_slot_target and can_afford(slot_entry):
                return slot_entry, f"中期优先开启第{unlocked_slots + 1}槽位"
            if can_afford(refresh_entry, early_refresh_max) and (
                not slot_entry
                or unlocked_slots >= mid_slot_target
                or chips >= int(slot_entry["cost"]) + int(refresh_entry["cost"]) + reserve
            ) and chips >= int(refresh_entry["cost"]) + max(reserve, int(refresh_budget)):
                return refresh_entry, "中期不耽误开槽前提下补充刷新次数"
            if deal_blocked_reason:
                return None, deal_blocked_reason
            if can_afford(deal_entry) and (
                unlocked_slots >= mid_slot_target
                or not slot_entry
                or int(slot_entry["cost"]) >= 10000
                or chips >= int(slot_entry["cost"]) + int(deal_entry["cost"]) + reserve
            ):
                return deal_entry, "中期资金宽裕，提升发牌次数"
            return None, f"中期攒钱开启第{mid_slot_target}槽（当前{unlocked_slots}槽，筹码{chips}）"

        # late phase（槽位优先保留常规 reserve；买发牌/刷新升级前须预留当回合剩余刷新预算，避免买完没钱刷新）
        late_upgrade_reserve = max(reserve, int(refresh_budget))
        if not deal_blocked_reason and deal_entry and int(deal_entry["cost"]) <= priority_deal_max and chips >= int(deal_entry["cost"]) + late_upgrade_reserve:
            return deal_entry, "后期优先补齐低价发牌次数+1，翻倍收益"
        if unlocked_slots < mid_slot_target:
            if can_afford(slot_entry):
                return slot_entry, f"后期补开第{unlocked_slots + 1}槽位"
            if deal_blocked_reason:
                return None, deal_blocked_reason
        if deal_entry and chips >= int(deal_entry["cost"]) + late_upgrade_reserve:
            return deal_entry, "后期槽位已满，全力拉满发牌次数"
        if refresh_entry and chips >= int(refresh_entry["cost"]) + late_upgrade_reserve:
            return refresh_entry, "后期补充刷新次数冲刺3级终局牌"
        return None, "后期筹码不足以购买升级（已预留本回合刷新预算）"

    # 通关模式：低价发牌次数+1与前期低价刷新优先，再开槽至 target_slots，满槽或后期解锁高阶发牌/刷新上限
    target_slots = int(eco.get("target_slots", 6))
    refresh_max = int(eco.get("refresh_max_cost", 1500))
    deal_max = int(eco.get("deal_max_cost", 3000))
    slot_max = int(eco.get("slot_max_cost", 10000))
    late_deal_max = int(eco.get("late_deal_max_cost", 20000))
    late_refresh_max = int(eco.get("late_refresh_max_cost", 5000))

    deal_entry = by_kind.get("deal")
    if (
        deal_entry
        and int(deal_entry["cost"]) <= min(deal_max, priority_deal_max)
        and chips >= int(deal_entry["cost"]) + reserve
    ):
        return deal_entry, "通关模式优先购买低价发牌次数+1，翻倍收益"

    refresh_entry = by_kind.get("refresh")
    if (
        phase == "early"
        and refresh_entry
        and int(refresh_entry["cost"]) <= min(refresh_max, 100)
        and chips >= int(refresh_entry["cost"]) + reserve
    ):
        return refresh_entry, "通关模式前期优先购买低价刷新次数搜寻1级核心"

    eff_deal_max = late_deal_max if (unlocked_slots >= target_slots or phase == "late") else deal_max
    eff_refresh_max = late_refresh_max if (unlocked_slots >= target_slots or phase == "late") else refresh_max

    for kind, max_cost, msg in [
        ("slot", slot_max, f"通关模式稳步开槽（目标{target_slots}槽）"),
        ("deal", eff_deal_max, "通关模式提升发牌次数"),
        ("refresh", eff_refresh_max, "通关模式补充刷新次数"),
    ]:
        if kind == "slot" and unlocked_slots >= target_slots:
            continue
        entry = by_kind.get(kind)
        req_reserve = max(reserve, int(refresh_budget)) if kind == "refresh" else reserve
        if entry and int(entry["cost"]) <= max_cost and chips >= int(entry["cost"]) + req_reserve:
            return entry, msg

    return None, "通关模式当前无需升级"


def evaluate_checkpoints(
    mode: str,
    current_round: int,
    chips: int | None,
    unlocked_slots: int,
    equipped_levels: dict[str, int],
    config: dict[str, Any],
    element: str,
) -> tuple[bool, str]:
    """凹分模式三节点重开校验；通关模式直接返回 (False, ...)。"""
    if mode != "score_attack":
        return False, "通关模式禁用所有重开校验"

    pool = get_element_pool(config, element)
    tier1_mult_names = pool.get("tier1_mult") or []
    tier1_chip_names = pool.get("tier1_chip") or []

    t1_mult_lv = _get_tier_level(equipped_levels, tier1_mult_names)
    t1_chip_lv = _get_tier_level(equipped_levels, tier1_chip_names)
    t1_total_lv = t1_mult_lv + t1_chip_lv

    cps = ((config.get("modes", {}) or {}).get("score_attack", {}) or {}).get("checkpoints", {}) or {}

    # 节点 1：前期胡牌校验（第 3 回合初，避开第 1 回合刚结束）
    cp1 = cps.get("cp1_early", {}) or {}
    if cp1.get("enabled", True):
        lo = int(cp1.get("trigger_elapsed_round_gte", 3))
        hi = int(cp1.get("trigger_elapsed_round_lte", 3))
        skip_chips = int(cp1.get("skip_if_chips_gte", 1000))
        if lo <= current_round <= hi and not (chips is not None and chips >= skip_chips):
            req_mult = bool(cp1.get("require_tier1_mult", True))
            min_total = int(cp1.get("min_tier1_total_level", 2))
            if (req_mult and t1_mult_lv < 1) and t1_total_lv < min_total:
                return (
                    True,
                    f"Checkpoint1(第{current_round}回合)未达标：未拿到1级倍率核心(Lv.{t1_mult_lv})，且1级核心合计Lv.{t1_total_lv}<{min_total}（筹码{chips}<{skip_chips}）",
                )

    # 节点 2：中期发育校验（第 6~7 回合；若已提前开出 6 槽，受保护不重开，避免刚花 10,000 开槽导致筹码短暂低于阈值而误重开）
    cp2 = cps.get("cp2_mid", {}) or {}
    if cp2.get("enabled", True):
        lo = int(cp2.get("trigger_elapsed_round_gte", 6))
        hi = int(cp2.get("trigger_elapsed_round_lte", 7))
        skip_chips = int(cp2.get("skip_if_chips_gte", 8000))
        if (
            lo <= current_round <= hi
            and unlocked_slots < 6
            and not (chips is not None and chips >= skip_chips)
        ):
            min_single = int(cp2.get("min_single_tier1_level", 4))
            min_total = int(cp2.get("min_tier1_total_level", 8))
            if max(t1_mult_lv, t1_chip_lv) < min_single and t1_total_lv < min_total:
                return (
                    True,
                    f"Checkpoint2(第{current_round}回合)未达标：1级核心最高Lv.{max(t1_mult_lv, t1_chip_lv)}<{min_single} 且合计Lv.{t1_total_lv}<{min_total}（筹码{chips}<{skip_chips}）",
                )

    # 节点 3：合格线校验（第 8~9 回合）
    cp3 = cps.get("cp3_slot", {}) or {}
    if cp3.get("enabled", True):
        lo = int(cp3.get("trigger_elapsed_round_gte", 8))
        hi = int(cp3.get("trigger_elapsed_round_lte", 9))
        if lo <= current_round <= hi:
            min_slots = int(cp3.get("min_unlocked_slots", 5))
            min_chips = int(cp3.get("min_chips_if_slot_missing", 1500))
            if unlocked_slots < min_slots and (chips is None or chips < min_chips):
                return (
                    True,
                    f"Checkpoint3(第{current_round}回合)未达标：已开槽位{unlocked_slots}<{min_slots} 且筹码{chips}<{min_chips}",
                )

    return False, ""


def score_contract_card(
    text: str,
    chips: int | None,
    element: str,
    config: dict[str, Any],
) -> tuple[float, int, float, str]:
    """合约评分：优先简单易完成 + 匹配当前主属性，奖励权重作为次要参考。"""
    contract_cfg = config.get("contract_strategy", {}) or {}
    pool = get_element_pool(config, element)
    reward_weights: dict[str, int] = contract_cfg.get("reward_keyword_weights", {}) or {}

    reward_score = 0.0
    for kw, w in reward_weights.items():
        if kw and kw in text:
            reward_score += float(w)

    if not contract_cfg.get("prefer_easy", True):
        return reward_score, 0, reward_score, "按奖励权重评分"

    diff_score = 0
    notes: list[str] = []
    m_rounds = re.search(r"(\d+)\s*回合内", text)
    rounds = max(1, int(m_rounds.group(1))) if m_rounds else 2
    diff_score += rounds * int(contract_cfg.get("per_round_bonus", 25))

    cleaned = text.replace(",", "").replace("，", "")
    m_chips = re.search(r"获取\s*(\d+)\s*筹码", cleaned)
    if m_chips:
        target_chips = int(m_chips.group(1))
        per_round = target_chips / rounds
        easy_th = float(contract_cfg.get("chips_easy_per_round", 700))
        med_th = float(contract_cfg.get("chips_medium_per_round", 1300))
        if per_round <= easy_th:
            diff_score += int(contract_cfg.get("chips_easy_bonus", 80))
            notes.append("筹码条件简单")
        elif per_round <= med_th:
            diff_score += int(contract_cfg.get("chips_medium_bonus", 20))
            notes.append("筹码条件中等")
        else:
            diff_score += int(contract_cfg.get("chips_hard_penalty", -100))
            notes.append("筹码条件偏难")
        if chips is not None and target_chips > max(chips * 2.5, 2500):
            diff_score -= 40
            notes.append("远超当前筹码")

    m_reveal = re.search(r"揭示\s*(\d+)\s*个", cleaned)
    if m_reveal:
        reveal_count = int(m_reveal.group(1))
        per_round = reveal_count / rounds
        easy_reveal = float(contract_cfg.get("reveal_easy_per_round", 2.0))
        if per_round <= easy_reveal:
            diff_score += int(contract_cfg.get("reveal_easy_bonus", 70))
            notes.append("揭示数量简单")
        else:
            diff_score += int(contract_cfg.get("reveal_hard_penalty", -40))
            notes.append("揭示数量偏多")

    el_kws = pool.get("element_keywords") or []
    if any(kw and kw in text for kw in el_kws):
        bonus = int(contract_cfg.get("match_active_element_bonus", 45))
        diff_score += bonus
        notes.append(f"匹配主属性{element}+{bonus}")

    total = float(diff_score) + reward_score * 0.4
    return total, diff_score, reward_score, "、".join(notes) or "常规合约"


def choose_pick_action(
    scored_candidates: list[dict[str, Any]],
    has_empty_slot: bool,
    equipped_slots: list[dict[str, Any]],
    config: dict[str, Any],
    element: str,
    mode: str,
    phase: str = "mid",
) -> tuple[str, dict[str, Any] | None, int | None, str]:
    """兜底选牌决策：正常情况下必定抓取/升级/删除替换星命牌，绝不轻易跳过。

    返回 (action, chosen_card, delete_slot_idx, reason)，其中 action 为 "pick" / "replace" / "skip"。
    """
    if not scored_candidates:
        return "skip", None, None, "无候选星命牌"

    best = scored_candidates[0]
    if best.get("has_arrow"):
        return "pick", best, None, "最优候选可直接升级"

    if has_empty_slot:
        return "pick", best, None, "底部仍有空槽位，兜底抓取最高分星命牌"

    # 硬护栏：过渡牌（如 命运捕手 / 对弈精英）严禁触发任何卖牌/替换动作
    if best["tier"] in TRANSITION_CARD_TIERS:
        upgradable_non_trans = [
            c for c in scored_candidates if c.get("has_arrow") and c.get("tier") not in TRANSITION_CARD_TIERS
        ]
        if upgradable_non_trans:
            upgradable_non_trans.sort(key=lambda item: item["score"], reverse=True)
            return "pick", upgradable_non_trans[0], None, "槽位已满且禁用过渡牌换牌，转而升级已有核心牌"
        return "skip", None, None, "槽位已满且候选为过渡牌，严禁卖牌换入"

    del_idx, del_reason = choose_card_to_delete(
        best["tier"],
        equipped_slots,
        config,
        element,
        mode,
        new_card_score=int(best.get("score", 0)),
        phase=phase,
    )
    if del_idx is not None:
        return "replace", best, del_idx, del_reason

    upgradable = [c for c in scored_candidates if c.get("has_arrow")]
    if upgradable:
        upgradable.sort(key=lambda item: item["score"], reverse=True)
        return "pick", upgradable[0], None, "槽位已满且无需换牌，兜底升级已有星命牌"

    return "skip", None, None, "槽位已满且均为保留核心牌，且无升级牌可选，跳过本轮选牌"


def should_click_continue_on_win(mode: str, config: dict[str, Any]) -> bool:
    """右侧出现「你赢了 / 继续对局」时，是否点击「继续对局」。"""
    if resolve_mode(mode) == "score_attack":
        return True
    clear_cfg = (config.get("modes", {}) or {}).get("clear", {}) or {}
    return not bool(clear_cfg.get("early_finish_on_win", True))


def rule_decide(state: GameState, config: dict[str, Any]) -> Decision:
    """Utility AI 统一纯决策入口：根据 GameState 计算所有合法动作评分并返回最优 Decision。"""
    mode = resolve_mode(state.mode)
    element = state.element or resolve_element(config, state.stage_name)
    total_rounds = max(1, int(state.total_rounds or 10))
    current_round = max(1, min(total_rounds, int(state.round_num or 1)))
    remaining_rounds = max(1, total_rounds - current_round + 1)
    _, phase = compute_round_phase(remaining_rounds, total_rounds)

    meta = config.get("meta", {}) or {}
    mode_cfg = (config.get("modes", {}) or {}).get(mode, {}) or {}
    max_refreshes = int(meta.get("max_refreshes_per_round", 10))
    refresh_min_reserve = int(mode_cfg.get("refresh_min_reserve", 20))

    equipped_levels: dict[str, int] = {}
    equipped_slots: list[dict[str, Any]] = []
    for c in state.equipped_cards:
        if c.name:
            equipped_levels[c.name] = max(equipped_levels.get(c.name, 0), int(c.level))
            equipped_slots.append(
                {
                    "slot_idx": int(c.slot_idx),
                    "name": c.name,
                    "level": int(c.level),
                    "expired": bool(c.expired),
                }
            )
    has_empty_slot = len(state.equipped_cards) < int(state.max_slots)

    # 候选列表：(utility_score, action_key, Decision)
    candidates: list[tuple[float, str, Decision]] = []
    scores: dict[str, float] = {}

    def add_candidate(utility: float, key: str, action: str, target: Any, delete_slot_idx: int | None, reason: str) -> None:
        scores[key] = round(float(utility), 2)
        candidates.append((float(utility), key, Decision(action, target, delete_slot_idx, reason, {})))

    # 1. 凹分模式 Checkpoint 重开校验
    if mode == "score_attack":
        should_restart, restart_reason = evaluate_checkpoints(
            mode=mode,
            current_round=current_round,
            chips=state.chips,
            unlocked_slots=state.max_slots,
            equipped_levels=equipped_levels,
            config=config,
            element=element,
        )
        if should_restart:
            add_candidate(10000.0, "restart", "restart", None, None, restart_reason)

    # 2. 失效星命牌（🚫）立即出售
    expired_cards = [c for c in state.equipped_cards if c.expired]
    if expired_cards:
        first_exp = expired_cards[0]
        add_candidate(
            9000.0,
            f"sell_expired:slot{first_exp.slot_idx}",
            "sell_expired",
            first_exp.name,
            first_exp.slot_idx,
            f"检测到槽位{first_exp.slot_idx + 1}「{first_exp.name}」已失效(🚫)，立即出售腾出槽位",
        )

    # 3. 左侧三大升级（阶段感知 + 倒数3~4回合保6槽硬锁 + 后期/买刷新预留本回合刷新费用）
    eff_refresh_reserve = 0 if phase == "late" else refresh_min_reserve
    refresh_budget = (
        _estimate_refresh_budget(int(state.refresh_left) + 1, int(state.refresh_cost), eff_refresh_reserve)
        if int(state.refresh_left) > 0
        else 0
    )
    upgrade_entries = [
        {"kind": kind, "cost": int(cost), "text": kind}
        for kind, cost in (state.upgrade_costs or {}).items()
        if int(cost) > 0
    ]
    chosen_upg, upg_reason = choose_upgrade_to_buy(
        entries=upgrade_entries,
        chips=int(state.chips),
        mode=mode,
        phase=phase,
        remaining_rounds=remaining_rounds,
        unlocked_slots=int(state.max_slots),
        config=config,
        refresh_budget=refresh_budget,
    )
    if chosen_upg is not None:
        kind = str(chosen_upg["kind"])
        if kind == "slot" and phase in {"mid", "late"}:
            util = 750.0
        elif kind == "refresh" and phase == "early":
            util = 750.0
        else:
            util = 620.0
        add_candidate(
            util,
            f"buy_upgrade:{kind}",
            "buy_upgrade",
            kind,
            None,
            f"{upg_reason}（费用{chosen_upg['cost']}）",
        )

    # 4. 商店抓牌 / 升级 / 删除替换（先买当前页 -> 再刷新买新一页；已装备且 <Lv.8 同名牌视为可直升；已满Lv.8与中后期/满槽过渡牌跳过）
    has_legal_pick = False
    if state.shop_cards and state.same_view_picks < 2:
        active_eq_lv = {
            c.name: int(c.level) for c in state.equipped_cards if not c.expired and c.name
        }
        block_trans = bool(mode_cfg.get("block_transition_after_early", True))
        scored_cards: list[dict[str, Any]] = []
        for idx, sc in enumerate(state.shop_cards):
            if not is_card_allowed(sc.name, config, element):
                continue
            if sc.name in active_eq_lv and active_eq_lv[sc.name] >= 8:
                continue
            eff_arrow = bool(sc.has_arrow) or (
                sc.name in active_eq_lv and active_eq_lv[sc.name] < 8
            )
            if block_trans and is_transition_blocked(
                sc.name, phase, has_empty_slot, config, element, can_upgrade=eff_arrow
            ):
                continue
            c_score, tier, c_reason = score_candidate_card(
                name=sc.name,
                has_arrow=eff_arrow,
                mode=mode,
                phase=phase,
                config=config,
                element=element,
                equipped_levels=equipped_levels,
                has_empty_slot=has_empty_slot,
            )
            scored_cards.append(
                {
                    "shop_idx": idx,
                    "name": sc.name,
                    "has_arrow": eff_arrow,
                    "box": sc.box,
                    "score": c_score,
                    "tier": tier,
                    "reason": c_reason,
                }
            )
        scored_cards.sort(key=lambda item: item["score"], reverse=True)
        for item in scored_cards:
            scores[f"card_score:{item['name']}"] = float(item["score"])

        pick_action, chosen_card, del_idx, pick_reason = choose_pick_action(
            scored_candidates=scored_cards,
            has_empty_slot=has_empty_slot,
            equipped_slots=equipped_slots,
            config=config,
            element=element,
            mode=mode,
            phase=phase,
        )
        if pick_action == "pick" and chosen_card is not None:
            has_legal_pick = True
            util = 200.0 + float(chosen_card["score"])
            add_candidate(
                util,
                f"pick_card:{chosen_card['name']}",
                "pick_card",
                chosen_card["name"],
                None,
                f"{pick_reason}（{chosen_card['reason']}）",
            )
        elif pick_action == "replace" and chosen_card is not None and del_idx is not None:
            has_legal_pick = True
            util = 200.0 + float(chosen_card["score"])
            add_candidate(
                util,
                f"replace_card:{chosen_card['name']}@slot{del_idx}",
                "replace_card",
                chosen_card["name"],
                del_idx,
                f"{pick_reason}（{chosen_card['reason']}）",
            )

    # 5. 刷新商店（买完当前页或当前页无合法抓牌动作时刷新；后期不保留额外最低储备以用尽刷新次数）
    can_refresh = (
        state.refreshes_used < max_refreshes
        and state.refresh_left > 0
        and state.chips >= state.refresh_cost + eff_refresh_reserve
        and (not state.shop_cards or state.same_view_picks >= 1 or not has_legal_pick)
    )
    if can_refresh:
        add_candidate(
            150.0,
            "refresh",
            "refresh",
            None,
            None,
            f"刷新商店获取新星命牌（剩余{state.refresh_left}次，费用{state.refresh_cost}）",
        )

    # 6. 兜底结束选牌并点击「回合开始」
    add_candidate(10.0, "start_round", "start_round", None, None, "本回合无可执行的升级/抓牌/刷新，开始回合")

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, _, best_decision = candidates[0]
    best_decision.scores = scores
    return best_decision


decide = rule_decide


def get_allowed_cards(config: dict[str, Any], element: str) -> set[str]:
    """返回当前主属性允许抓取的卡牌白名单（本属性核心/过渡 + 允许的通用过渡牌）。"""
    pool = get_element_pool(config, element)
    neutral = config.get("neutral_cards", {}) or {}
    allowed: set[str] = set()
    for key in ("tier1_mult", "tier1_chip", "tier2_core", "tier3_endgame", "transition_element"):
        for nm in pool.get(key) or []:
            if nm:
                allowed.add(str(nm).strip())
    for key in ("transition_preferred", "steady_floor"):
        for nm in neutral.get(key) or []:
            if nm:
                allowed.add(str(nm).strip())
    return allowed


def is_card_allowed(name: str, config: dict[str, Any], element: str) -> bool:
    """严格判定某张牌是否属于当前流派允许白名单。"""
    pool = get_element_pool(config, element)
    neutral = config.get("neutral_cards", {}) or {}
    return classify_card(name, pool, neutral) in ALLOWED_CARD_TIERS


def is_core_card(name: str, config: dict[str, Any], element: str) -> bool:
    """判定某张牌是否属于当前流派受保护核心牌（禁止替换/删除）。"""
    pool = get_element_pool(config, element)
    neutral = config.get("neutral_cards", {}) or {}
    return classify_card(name, pool, neutral) in TARGET_CORE_TIERS


def is_transition_card(name: str, config: dict[str, Any], element: str) -> bool:
    """判定某张牌是否属于中立前期过渡牌（如 命运捕手 / 对弈精英 / 衡度天下）。"""
    pool = get_element_pool(config, element)
    neutral = config.get("neutral_cards", {}) or {}
    return classify_card(name, pool, neutral) in TRANSITION_CARD_TIERS


def is_transition_blocked(
    name: str,
    phase: str,
    has_empty_slot: bool,
    config: dict[str, Any],
    element: str,
    *,
    can_upgrade: bool = False,
) -> bool:
    """硬护栏：过渡牌仅允许前期(early)且有空槽时抓取，中后期或满槽后一律屏蔽（禁止新买与升星）。"""
    del can_upgrade
    if not is_transition_card(name, config, element):
        return False
    return phase != "early" or not has_empty_slot


def filter_legal_contracts(
    contracts: list[dict[str, Any]],
    active_element: str,
) -> tuple[list[dict[str, Any]], bool]:
    """过滤异属性合约；返回 (合法合约列表, 是否全部为异属性止损放开)。"""
    allowed_elems = {str(active_element).strip().lower(), "generic", "unknown", ""}
    compatible = [
        c
        for c in contracts
        if str(c.get("element", "generic") or "generic").strip().lower() in allowed_elems
    ]
    if compatible:
        return compatible, False
    return list(contracts), True


def compute_legal_actions(state: GameState, config: dict[str, Any]) -> list[dict[str, Any]]:
    """根据当前筹码、槽位、刷新次数与牌面计算精确的合法动作白名单（硬护栏）。"""
    mode = resolve_mode(state.mode)
    element = state.element or resolve_element(config, state.stage_name)
    meta = config.get("meta", {}) or {}
    max_refreshes = int(meta.get("max_refreshes_per_round", 10))
    pool = get_element_pool(config, element)
    neutral = config.get("neutral_cards", {}) or {}

    legal: list[dict[str, Any]] = []

    def add(
        action: str,
        target: str | None,
        desc: str,
        delete_slot_idx: int | None = None,
        card_name: str | None = None,
    ) -> None:
        legal.append(
            {
                "action": action,
                "target": target,
                "desc": desc,
                "delete_slot_idx": delete_slot_idx,
                "card_name": card_name,
            }
        )

    # 1. 凹分模式允许重开
    if mode == "score_attack":
        add("restart", None, "凹分模式重开本局")

    # 2. 失效星命牌可出售腾位
    for c in state.equipped_cards:
        if c.expired:
            add(
                "sell_expired",
                f"slot{c.slot_idx}",
                f"出售失效星命牌 槽位{c.slot_idx + 1}「{c.name}」",
                delete_slot_idx=int(c.slot_idx),
                card_name=c.name,
            )

    # 3. 左侧三大升级
    upgrade_labels = {"slot": "槽位数+1", "deal": "发牌次数+1", "refresh": "刷新次数+1"}
    for kind in ("slot", "deal", "refresh"):
        cost = int((state.upgrade_costs or {}).get(kind, 0) or 0)
        if cost <= 0 or int(state.chips) < cost:
            continue
        if kind == "slot" and int(state.max_slots) >= 6:
            continue
        add("buy_upgrade", kind, f"购买升级 {upgrade_labels[kind]}（费用{cost}）")

    # 4. 抓牌 / 升级 & 5. 替换非核心牌（严格过滤异属性 + 屏蔽中后期/满槽过渡牌 + 满槽允许直升<Lv.8核心）
    total_rounds = max(1, int(state.total_rounds or 10))
    current_round = max(1, min(total_rounds, int(state.round_num or 1)))
    remaining_rounds = max(1, total_rounds - current_round + 1)
    _, phase = compute_round_phase(remaining_rounds, total_rounds)

    equipped_by_name: dict[str, EquippedCard] = {}
    for eq in state.equipped_cards:
        if eq.expired or not eq.name:
            continue
        prev = equipped_by_name.get(eq.name)
        if prev is None or int(eq.level) > int(prev.level):
            equipped_by_name[eq.name] = eq

    has_empty_slot = len(state.equipped_cards) < int(state.max_slots)
    if state.shop_cards and int(state.same_view_picks) < 2:
        seen_names: set[str] = set()
        for sc in state.shop_cards:
            name = str(sc.name).strip()
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            if not is_card_allowed(name, config, element):
                continue
            eq_match = equipped_by_name.get(name)
            can_upg_eq = eq_match is not None and int(eq_match.level) < 8
            if is_transition_blocked(
                name, phase, has_empty_slot, config, element, can_upgrade=can_upg_eq
            ):
                continue

            if eq_match is not None:
                if int(eq_match.level) < 8:
                    add(
                        "pick_card",
                        name,
                        f"升级已装备星命牌「{name}」(Lv.{eq_match.level}→{int(eq_match.level) + 1}，无需空槽)",
                        card_name=name,
                    )
                continue

            if sc.has_arrow or has_empty_slot:
                tag = "升级已有牌" if sc.has_arrow else "放入空槽"
                add("pick_card", name, f"选择星命牌「{name}」（{tag}）", card_name=name)
            else:
                if is_transition_card(name, config, element):
                    continue
                for eq in state.equipped_cards:
                    if eq.expired:
                        continue
                    eq_tier = classify_card(eq.name, pool, neutral)
                    if eq_tier in TARGET_CORE_TIERS:
                        continue
                    add(
                        "replace_card",
                        f"{name}@slot{eq.slot_idx}",
                        f"用「{name}」替换槽位{eq.slot_idx + 1}「{eq.name}」(Lv.{eq.level}, {eq_tier})",
                        delete_slot_idx=int(eq.slot_idx),
                        card_name=name,
                    )

    # 6. 刷新商店 & 7. 回合开始（硬约束：有可用刷新且筹码足够时，禁止提前 start_round）
    can_refresh = (
        int(state.refreshes_used) < max_refreshes
        and int(state.refresh_left) > 0
        and int(state.chips) >= int(state.refresh_cost)
    )
    if can_refresh:
        add(
            "refresh",
            None,
            f"刷新商店（剩余{state.refresh_left}次，费用{state.refresh_cost}）",
        )
    else:
        add("start_round", None, "结束选牌并开始本回合")

    return legal
