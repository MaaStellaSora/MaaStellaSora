"""命运星牌局 CustomAction 交互层（接入双模式阶段感知决策引擎）。"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from utils import logger as logger_module

from .strategy_engine import (
    Decision,
    EquippedCard,
    GameState,
    ShopCard,
    choose_card_to_delete,
    choose_pick_action,
    choose_upgrade_to_buy,
    compute_round_phase,
    evaluate_checkpoints,
    filter_legal_contracts,
    mode_display_name,
    phase_display_name,
    resolve_element,
    resolve_mode,
    rule_decide,
    score_candidate_card,
    score_contract_card,
    should_click_continue_on_win,
)

logger = logger_module.get_logger(__name__)

OCR_NODE = "__星牌局_通用OCR"
TEMPLATE_NODE = "__星牌局_模板识别"
AGENT_DIR = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = AGENT_DIR / "agent_config"
CONFIG_DIR = AGENT_DIR.parent / "config"
DECISION_LOG_DIR = AGENT_DIR.parent / "debug" / "agent" / "star_card_decision"

PAUSE_BTN_TEMPLATE = "event_star_card/pause_btn.png"
UPGRADE_ARROW_TEMPLATE = "event_star_card/card_upgrade_arrow.png"
TRASH_BTN_TEMPLATE = "event_star_card/trash_btn.png"
EXPIRED_BADGE_TEMPLATE = "event_star_card/card_expired_badge.png"

# 底部 6 个星命牌槽位中心坐标（1280×720 客户区归一化）
SLOT_CENTERS: list[tuple[int, int]] = [
    (315, 600),
    (445, 600),
    (575, 600),
    (705, 600),
    (835, 600),
    (965, 600),
]

# 底部 6 个星命牌右上角 Lv 标识 ROI（仅用于快速同步已装备等级）
SLOT_LV_ROIS: list[list[int]] = [
    [cx + 5, 515, 65, 42] for cx, _ in SLOT_CENTERS
]

# 底部 6 个星命牌右下角失效禁用(🚫)角标 ROI
SLOT_EXPIRED_ROIS: list[list[int]] = [
    [cx + 5, 630, 72, 72] for cx, _ in SLOT_CENTERS
]

_RUN_STATE: dict[str, Any] = {
    "run_id": "",
    "stage_name": None,
    "total_rounds": None,
    "last_remaining_rounds": None,
    "unlocked_slots": 3,
    "equipped": {},  # slot_idx (int) -> {"name": str, "level": int}
}


def _load_config(context: Context) -> dict[str, Any]:
    """每次执行时热加载策略配置文件，方便用户随时微调。"""
    node_data = context.get_node_data("__星牌局_策略配置") or {}
    strategy_file = str(node_data.get("attach", {}).get("strategy_file", "")).strip()

    strategy_path = Path(strategy_file).with_suffix(".json")
    if not strategy_file:
        strategy_path = Path("star_card_strategy.json")
        config_path = TEMPLATE_DIR / strategy_path
    else:
        config_path = CONFIG_DIR / strategy_path

    if strategy_path.is_absolute() or ".." in strategy_path.parts:
        logger.warning(
            "$agent.custom.action.star_card._load_config.strategy_file_invalid",
            {"strategy_file": str(strategy_path)},
        )
        return {}

    if not config_path.exists():
        logger.warning(
            "$agent.custom.action.star_card._load_config.strategy_file_not_found",
            {"config_path": str(config_path)},
        )
        return {}
    try:
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception as exc:
        logger.error(
            "$agent.custom.action.star_card._load_config.strategy_file_read_failed",
            {"exc": exc},
        )
    return {}


def _parse_param(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    text = str(raw).strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _read_config_node_params(context: Context, node_name: str) -> dict[str, Any]:
    """从独立配置节点读取 attach（优先）或 custom_action_param，避免多选项 override 互相覆盖。"""
    try:
        raw = context.get_node_data(node_name)
    except Exception:
        return {}
    data = _parse_param(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
    if not isinstance(data, dict):
        return {}
    attach = data.get("attach")
    if isinstance(attach, dict) and attach:
        return dict(attach)
    action = data.get("action")
    if isinstance(action, dict):
        param = action.get("param")
        if isinstance(param, dict) and "custom_action_param" in param:
            return _parse_param(param.get("custom_action_param"))
    if "custom_action_param" in data:
        return _parse_param(data.get("custom_action_param"))
    return {}


def _resolve_merged_params(context: Context, argv: CustomAction.RunArg) -> dict[str, Any]:
    merged: dict[str, Any] = _parse_param(argv.custom_action_param)
    for node_name in ("__星牌局_配置_自动重开",):
        node_params = _read_config_node_params(context, node_name)
        if node_params:
            merged.update(node_params)
    return merged


def _to_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in {"true", "1", "yes", "on"}:
            return True
        if lower in {"false", "0", "no", "off"}:
            return False
    return bool(value)


def _parse_int(text: str) -> int | None:
    if not text:
        return None
    cleaned = text.replace(",", "").replace("，", "").replace(" ", "")
    match = re.search(r"\d+", cleaned)
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


def _screencap(context: Context) -> Any:
    return context.tasker.controller.post_screencap().wait().get()


def _click(context: Context, x: int, y: int) -> bool:
    return context.tasker.controller.post_click(int(x), int(y)).wait().succeeded


def _click_box(context: Context, box: list[int] | tuple[int, ...]) -> bool:
    x, y, w, h = box
    return _click(context, x + w // 2, y + h // 2)


def _swipe(
    context: Context,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    duration_ms: int = 350,
) -> bool:
    return (
        context.tasker.controller.post_swipe(int(x1), int(y1), int(x2), int(y2), duration_ms)
        .wait()
        .succeeded
    )


def _ocr_region(context: Context, image: Any, roi: list[int]) -> list[Any]:
    if image is None or getattr(image, "size", 0) == 0:
        return []
    override = {
        OCR_NODE: {
            "recognition": {
                "type": "OCR",
                "param": {
                    "roi": roi,
                    "threshold": 0.5,
                },
            }
        }
    }
    detail = context.run_recognition(OCR_NODE, image, override)
    if not detail or not detail.filtered_results:
        return []
    return list(detail.filtered_results)


def _match_template(
    context: Context,
    image: Any,
    template: str,
    roi: list[int],
    threshold: float = 0.7,
) -> list[Any]:
    if image is None or getattr(image, "size", 0) == 0:
        return []
    override = {
        TEMPLATE_NODE: {
            "recognition": {
                "type": "TemplateMatch",
                "param": {
                    "template": [template],
                    "roi": roi,
                    "threshold": threshold,
                },
            }
        }
    }
    detail = context.run_recognition(TEMPLATE_NODE, image, override)
    if not detail or not detail.filtered_results:
        return []
    return list(detail.filtered_results)


def _read_remaining_rounds(context: Context, image: Any) -> int | None:
    results = _ocr_region(context, image, [440, 15, 400, 75])
    combined = " ".join(r.text for r in results)
    match = re.search(r"剩余\s*(\d+)\s*回合", combined)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\s*回合", combined)
    if match:
        return int(match.group(1))
    return None


def _parse_chip_value(text: str) -> int | None:
    """解析筹码数值，兼容千分位逗号与 万/w/K/M 缩写（如 570,552 / 57.2万 / 570.5K）。"""
    if not text:
        return None
    cleaned = text.replace(",", "").replace("，", "").replace(" ", "").strip()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(万|[wWkKmM])?", cleaned)
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    unit = (m.group(2) or "").lower()
    if unit in {"万", "w"}:
        val *= 10_000.0
    elif unit == "k":
        val *= 1_000.0
    elif unit == "m":
        val *= 1_000_000.0
    return int(round(val))


def _read_chips(context: Context, image: Any) -> int | None:
    results = _ocr_region(context, image, [1050, 10, 220, 65])
    for r in results:
        val = _parse_chip_value(r.text)
        if val is not None:
            return val
    return None


def _update_run_state(remaining_rounds: int | None, default_total_rounds: int) -> int:
    last = _RUN_STATE.get("last_remaining_rounds")
    total_rounds = int(_RUN_STATE.get("total_rounds") or default_total_rounds)

    if remaining_rounds is not None:
        # 防止单帧 OCR 误读 remaining_rounds 导致误重置整局状态与已装备卡表
        is_new_run = (
            last is None
            or (remaining_rounds >= default_total_rounds and last < default_total_rounds)
            or (remaining_rounds > last + 1)
        )
        if is_new_run:
            total_rounds = max(int(remaining_rounds), default_total_rounds)
            _RUN_STATE["run_id"] = f"{int(time.time())}_{random.randint(1000, 9999)}"
            _RUN_STATE["total_rounds"] = total_rounds
            _RUN_STATE["unlocked_slots"] = 3
            _RUN_STATE["equipped"] = {}
            logger.info(
                "$agent.custom.action.star_card._update_run_state.new_run",
                {
                    "run_id": _RUN_STATE["run_id"],
                    "total_rounds": total_rounds,
                    "remaining_rounds": remaining_rounds,
                },
            )
        _RUN_STATE["last_remaining_rounds"] = remaining_rounds

    return int(_RUN_STATE.get("total_rounds") or default_total_rounds)


def _append_decision_log(
    state: GameState,
    decision: Decision,
    meta: dict[str, Any] | None = None,
) -> None:
    """异常安全地追加写入统一决策日志（JSONL），绝不因写日志失败中断挂机。"""
    info = meta or {}
    log_path = DECISION_LOG_DIR / f"{time.strftime('%Y-%m-%d')}.jsonl"
    record = {
        "ts": round(time.time(), 3),
        "engine": str(info.get("engine", "rule")),
        "mode": str(info.get("mode", "star_card")),
        "latency_ms": float(info.get("latency_ms", 0.0)),
        "reason": str(info.get("reason", decision.reason)),
        "run_id": state.run_id,
        "state": state.to_dict(),
        "decision": decision.to_dict(),
    }
    try:
        DECISION_LOG_DIR.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _equipped_levels_map() -> dict[str, int]:
    levels: dict[str, int] = {}
    equipped: dict[int, dict[str, Any]] = _RUN_STATE.get("equipped", {}) or {}
    for info in equipped.values():
        name = str(info.get("name", "")).strip()
        lv = int(info.get("level", 1) or 1)
        if name:
            levels[name] = max(levels.get(name, 0), lv)
    return levels


def _equipped_slots_list() -> list[dict[str, Any]]:
    equipped: dict[int, dict[str, Any]] = _RUN_STATE.get("equipped", {}) or {}
    return [
        {
            "slot_idx": int(idx),
            "name": str(info.get("name", "")).strip(),
            "level": int(info.get("level", 1) or 1),
        }
        for idx, info in sorted(equipped.items())
        if info.get("name")
    ]


def _format_board_summary() -> str:
    slots = _equipped_slots_list()
    if not slots:
        return "空/未记录"
    return ", ".join(f"[{s['slot_idx'] + 1}]{s['name']} Lv.{s['level']}" for s in slots)


def _clean_card_name(text: str) -> str:
    """清理 OCR 卡牌名末尾的 +1 / ＋1 等强化后缀与多余空白。"""
    cleaned = re.sub(r"\s+", "", text or "")
    cleaned = re.sub(r"[+＋]\s*\d+$", "", cleaned)
    return cleaned.strip()


def _sync_board_levels(context: Context, image: Any) -> list[int]:
    """快速 OCR 底部各槽位右上角的 Lv.X 数字并更新已知槽位等级；返回屏幕上有等级但未记录的槽位下标。"""
    equipped: dict[int, dict[str, Any]] = _RUN_STATE.setdefault("equipped", {})
    max_observed_idx = -1
    missing_indices: list[int] = []
    for idx, roi in enumerate(SLOT_LV_ROIS):
        items = _ocr_region(context, image, roi)
        if not items:
            continue
        text = " ".join(r.text for r in items)
        m = re.search(r"[Ll][Vv]\.?\s*(\d+)", text)
        if m:
            lv = int(m.group(1))
            if not (1 <= lv <= 8):
                continue
            max_observed_idx = max(max_observed_idx, idx)
            if idx in equipped:
                old_lv = int(equipped[idx].get("level", 1))
                # 防止单帧 OCR 把 Lv.1 误读为 Lv.7：无详情页确认时拒绝单步跳变 > 2
                if lv > old_lv and (lv - old_lv) <= 2:
                    equipped[idx]["level"] = lv
            else:
                missing_indices.append(idx)
    if max_observed_idx + 1 > int(_RUN_STATE.get("unlocked_slots", 3)):
        _RUN_STATE["unlocked_slots"] = max_observed_idx + 1
    return missing_indices


def _inspect_missing_slots(context: Context, indices: list[int]) -> None:
    """仅点开指定的缺失槽位读取卡牌名与等级，用于修复底部状态失同步。"""
    equipped: dict[int, dict[str, Any]] = _RUN_STATE.setdefault("equipped", {})
    for idx in indices:
        if context.tasker.stopping or idx < 0 or idx >= len(SLOT_CENTERS):
            return
        sx, sy = SLOT_CENTERS[idx]
        _click(context, sx, sy)
        time.sleep(0.35)
        detail_img = _screencap(context)
        back_btns = _ocr_region(context, detail_img, [520, 580, 240, 100])
        if not any("返回" in r.text for r in back_btns):
            continue
        title_items = _ocr_region(context, detail_img, [440, 95, 400, 75])
        name = _clean_card_name("".join(r.text.strip() for r in title_items))
        lv_items = _ocr_region(context, detail_img, [640, 210, 120, 60])
        lv_text = " ".join(r.text for r in lv_items)
        m_lv = re.search(r"[Ll][Vv]\.?\s*(\d+)", lv_text)
        lv = int(m_lv.group(1)) if m_lv else int(equipped.get(idx, {}).get("level", 1) or 1)
        if name:
            equipped[idx] = {"name": name, "level": lv}
            logger.info(
                "$agent.custom.action.star_card._sync_board_levels.missing_slot",
                {"slot": idx + 1, "name": name, "level": lv},
            )
        back_target = next((r for r in back_btns if "返回" in r.text), None)
        if back_target is not None:
            _click_box(context, back_target.box)
        else:
            _click(context, 640, 630)
        time.sleep(0.3)


def _inspect_equipped_slots(context: Context, max_slots: int = 6) -> None:
    """按需点开底部已装备槽位读取卡牌名与等级（用于删牌前或 Checkpoint 校验兜底）。"""
    equipped: dict[int, dict[str, Any]] = _RUN_STATE.setdefault("equipped", {})
    unlocked = max(int(_RUN_STATE.get("unlocked_slots", 3)), 3)
    limit = min(max_slots, unlocked)
    for idx in range(limit):
        if context.tasker.stopping:
            return
        sx, sy = SLOT_CENTERS[idx]
        _click(context, sx, sy)
        time.sleep(0.35)
        detail_img = _screencap(context)
        back_btns = _ocr_region(context, detail_img, [520, 580, 240, 100])
        if not any("返回" in r.text for r in back_btns):
            continue
        title_items = _ocr_region(context, detail_img, [440, 95, 400, 75])
        name = _clean_card_name("".join(r.text.strip() for r in title_items))
        lv_items = _ocr_region(context, detail_img, [640, 210, 120, 60])
        lv_text = " ".join(r.text for r in lv_items)
        m_lv = re.search(r"[Ll][Vv]\.?\s*(\d+)", lv_text)
        lv = int(m_lv.group(1)) if m_lv else int(equipped.get(idx, {}).get("level", 1) or 1)
        if name:
            equipped[idx] = {"name": name, "level": lv}
        back_target = next((r for r in back_btns if "返回" in r.text), None)
        if back_target is not None:
            _click_box(context, back_target.box)
        else:
            _click(context, 640, 630)
        time.sleep(0.3)


def _delete_slot_card(context: Context, slot_idx: int, action_delay_s: float) -> bool:
    """打开指定底部槽位详情页 -> 点击右下角垃圾桶 -> 确认删除。"""
    if slot_idx < 0 or slot_idx >= len(SLOT_CENTERS):
        return False
    sx, sy = SLOT_CENTERS[slot_idx]
    _click(context, sx, sy)
    time.sleep(0.4)
    detail_img = _screencap(context)
    back_btns = _ocr_region(context, detail_img, [520, 580, 240, 100])
    if not any("返回" in r.text for r in back_btns):
        logger.warning(
            "$agent.custom.action.star_card._delete_slot_card.detail_not_open",
            {"slot": slot_idx + 1},
        )
        return False

    trash_matches = _match_template(
        context, detail_img, TRASH_BTN_TEMPLATE, [1160, 580, 120, 130], threshold=0.65
    )
    if trash_matches:
        _click_box(context, trash_matches[0].box)
    else:
        _click(context, 1225, 645)
    time.sleep(0.4)

    popup_img = _screencap(context)
    confirm_btns = _ocr_region(context, popup_img, [640, 455, 280, 100])
    confirm_target = next((r for r in confirm_btns if "确认" in r.text), None)
    if confirm_target is not None:
        _click_box(context, confirm_target.box)
        time.sleep(0.4)

    equipped: dict[int, dict[str, Any]] = _RUN_STATE.setdefault("equipped", {})
    equipped.pop(slot_idx, None)
    time.sleep(action_delay_s)
    return True


def _sell_expired_cards(context: Context, image: Any, action_delay_s: float) -> int:
    """检测底部带有红色禁用/失效角标(🚫)的星命牌并立即出售腾出槽位。"""
    sold = 0
    for _ in range(6):
        if context.tasker.stopping:
            break
        found_idx: int | None = None
        for idx, roi in enumerate(SLOT_EXPIRED_ROIS):
            if _match_template(context, image, EXPIRED_BADGE_TEMPLATE, roi, threshold=0.68):
                found_idx = idx
                break
        if found_idx is None:
            break
        logger.info(
            "$agent.custom.action.star_card._sell_expired_slots.expired_card",
            {"slot": found_idx + 1},
        )
        if _delete_slot_card(context, found_idx, action_delay_s):
            sold += 1
            image = _screencap(context)
        else:
            break
    return sold


def _click_pause_button(context: Context, image: Any) -> bool:
    matches = _match_template(context, image, PAUSE_BTN_TEMPLATE, [0, 0, 140, 110], threshold=0.65)
    if matches:
        return _click_box(context, matches[0].box)
    return _click(context, 50, 42)


def _infer_unlocked_slots_from_cost(slot_cost: int | None) -> int:
    """根据官方槽位升级费用阶梯(1000/2000/10000，含半价折扣)反推当前至少已解锁的槽位数。"""
    current = int(_RUN_STATE.get("unlocked_slots", 3))
    if slot_cost is not None:
        if slot_cost >= 5000:
            current = max(current, 5)
        elif slot_cost == 2000:
            current = max(current, 4)
    _RUN_STATE["unlocked_slots"] = min(6, current)
    return _RUN_STATE["unlocked_slots"]


def _scan_upgrades(context: Context, image: Any) -> list[dict[str, Any]]:
    # 1280×720 实机精确非重叠 ROI（避免中栏同时吞入「槽位数+1」和「刷新次数+1」标签）
    upgrade_bands = [
        [15, 105, 270, 75],  # 每回合发牌次数+1 (y=118..164)
        [15, 185, 270, 75],  # 星命牌槽位数+1   (y=200..241)
        [15, 265, 270, 75],  # 星命牌刷新次数+1 (y=278..321)
    ]
    entries: list[dict[str, Any]] = []
    for band in upgrade_bands:
        items = _ocr_region(context, image, band)
        if not items:
            continue
        full_text = " ".join(r.text for r in items)
        cost: int | None = None
        for r in reversed(items):
            t = r.text.strip()
            if any(skip in t for skip in ("+1", "＋1", "次数", "槽位", "栏位", "发牌", "刷新", "更新")):
                continue
            c = _parse_int(t)
            if c is not None and c >= 10:
                cost = c
                break
        if cost is None:
            continue
        kind: str | None = None
        if any(k in full_text for k in ("槽位", "栏位")):
            kind = "slot"
        elif "发牌" in full_text:
            kind = "deal"
        elif any(k in full_text for k in ("刷新", "更新")):
            kind = "refresh"
        if kind:
            entries.append({"kind": kind, "cost": cost, "band": band, "text": full_text})
    return entries


def _buy_upgrades(
    context: Context,
    config: dict[str, Any],
    mode: str,
    phase: str,
    remaining_rounds: int | None,
    chips: int | None,
    action_delay_s: float,
) -> int | None:
    if chips is None:
        return chips
    max_buys = int((config.get("meta", {}) or {}).get("max_upgrade_buys_per_round", 8))

    for _ in range(max_buys):
        if context.tasker.stopping:
            break
        image = _screencap(context)
        current_chips = _read_chips(context, image)
        if current_chips is not None:
            chips = current_chips
        entries = _scan_upgrades(context, image)
        unlocked = int(_RUN_STATE.get("unlocked_slots", 3))
        chosen, reason = choose_upgrade_to_buy(
            entries=entries,
            chips=chips,
            mode=mode,
            phase=phase,
            remaining_rounds=remaining_rounds,
            unlocked_slots=unlocked,
            config=config,
        )
        if chosen is None:
            logger.info(
                "$agent.custom.action.star_card._choose_upgrade.skip",
                {
                    "mode": mode_display_name(mode),
                    "phase": phase_display_name(phase),
                    "reason": reason,
                },
            )
            break

        logger.info(
            "$agent.custom.action.star_card._choose_upgrade.buy",
            {
                "mode": mode_display_name(mode),
                "phase": phase_display_name(phase),
                "kind": chosen["kind"],
                "cost": chosen["cost"],
                "chips": chips,
                "reason": reason,
            },
        )
        _click_box(context, chosen["band"])
        time.sleep(action_delay_s)
        chips -= int(chosen["cost"])
        if chosen["kind"] == "slot":
            _RUN_STATE["unlocked_slots"] = min(6, int(_RUN_STATE.get("unlocked_slots", 3)) + 1)
            logger.info(
                "$agent.custom.action.star_card._choose_upgrade.slot_updated",
                {"slots": _RUN_STATE["unlocked_slots"]},
            )

    return chips


def _parse_refresh_info(context: Context, image: Any) -> tuple[int, int, list[int] | None]:
    roi = [540, 390, 200, 105]
    results = _ocr_region(context, image, roi)
    if not results:
        return 0, 999999, None
    combined = " ".join(r.text for r in results)
    left = 0
    cost = 20
    box = results[0].box

    m_refresh = re.search(r"刷新\s*[\(（]\s*(\d+)\s*/\s*(\d+)\s*[\)）]", combined)
    if m_refresh:
        left = int(m_refresh.group(1))
    else:
        m_ratio = re.search(r"(\d+)\s*/\s*(\d+)", combined)
        if m_ratio:
            left = int(m_ratio.group(1))

    for r in results:
        if "刷新" in r.text:
            box = r.box
            continue
        c = _parse_int(r.text)
        if c is not None and c > 0:
            cost = c

    return left, cost, box


def _normalize_stage_text(text: str) -> str:
    return re.sub(r"\s+", "", text).replace("境", "镜")


def _stage_matches(target_stage: str, ocr_text: str) -> bool:
    norm_target = _normalize_stage_text(target_stage)
    norm_text = _normalize_stage_text(ocr_text)
    if not norm_target or not norm_text:
        return False
    if norm_target in norm_text:
        return True
    core_prefix = re.sub(r"之镜$", "", norm_target)
    if len(core_prefix) >= 2 and core_prefix in norm_text:
        return True
    return False


@AgentServer.custom_action("star_card_select_stage")
class StarCardSelectStage(CustomAction):
    """在命运星牌局选关界面定位并点击目标关卡（支持左右拖动查找）。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _parse_param(argv.custom_action_param)
        stage_name = str(params.get("stage_name", "终焉之镜")).strip() or "终焉之镜"
        _RUN_STATE["stage_name"] = stage_name
        stage_roi = [40, 420, 1200, 260]
        logger.info(
            "$agent.custom.action.star_card.star_card_select_stage.searching",
            {"stage_name": stage_name},
        )

        def find_and_click() -> bool:
            if context.tasker.stopping:
                return False
            img = _screencap(context)
            results = _ocr_region(context, img, stage_roi)
            texts = [r.text.strip() for r in results if r.text.strip()]
            logger.info(
                "$agent.custom.action.star_card.star_card_select_stage.recognized",
                {"texts": texts},
            )
            for r in results:
                text = r.text.strip()
                if _stage_matches(stage_name, text):
                    logger.info(
                        "$agent.custom.action.star_card.star_card_select_stage.matched",
                        {"text": text, "stage_name": stage_name},
                    )
                    return _click_box(context, r.box)
            return False

        if find_and_click():
            time.sleep(0.8)
            return True

        for _ in range(4):
            if context.tasker.stopping:
                return False
            _swipe(context, 960, 560, 320, 560, 600)
            time.sleep(0.7)
            if find_and_click():
                time.sleep(0.8)
                return True

        for _ in range(6):
            if context.tasker.stopping:
                return False
            _swipe(context, 320, 560, 960, 560, 600)
            time.sleep(0.7)
            if find_and_click():
                time.sleep(0.8)
                return True

        logger.warning(
            "$agent.custom.action.star_card.star_card_select_stage.not_found",
            {"stage_name": stage_name},
        )
        return False


def _wait_for_shop_stable(context: Context, max_wait_s: float = 2.0, poll_s: float = 0.25) -> Any:
    """等待商店元素稳定出现，避免高分连击动画期间抢跑识别出空商店/0 刷新。"""
    deadline = time.time() + max_wait_s
    last_img = _screencap(context)
    while time.time() < deadline and not context.tasker.stopping:
        cards = _ocr_region(context, last_img, [340, 330, 600, 65])
        refresh_items = _ocr_region(context, last_img, [540, 390, 200, 105])
        if cards or any("刷新" in r.text for r in refresh_items):
            return last_img
        time.sleep(poll_s)
        last_img = _screencap(context)
    return last_img


@AgentServer.custom_action("star_card_round_decide")
class StarCardRoundDecide(CustomAction):
    """回合准备阶段：标准 Observe -> decide(GameState, config) -> JSONL日志 -> Act 循环。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _resolve_merged_params(context, argv)
        enable_auto_restart = _to_bool(params.get("enable_auto_restart"), True)
        return self.run_round_prep(
            context,
            enable_auto_restart,
            start_keywords=("回合", "开始"),
        )

    def run_round_prep(
        self,
        context: Context,
        enable_auto_restart: bool,
        start_keywords: tuple[str, ...] = ("回合", "开始"),
    ) -> bool:
        mode_key = resolve_mode(enable_auto_restart)
        mode_cn = mode_display_name(mode_key)
        state_mode = "high_score" if mode_key == "score_attack" else "clear"

        config = _load_config(context)
        meta = config.get("meta", {}) or {}
        default_total = int(meta.get("default_total_rounds", 10))
        action_delay_s = max(0.1, int(meta.get("action_delay_ms", 500)) / 1000.0)
        refresh_delay_s = max(0.2, int(meta.get("refresh_delay_ms", 800)) / 1000.0)
        element = resolve_element(config, _RUN_STATE.get("stage_name"))

        image = _wait_for_shop_stable(context)
        remaining_rounds = _read_remaining_rounds(context, image)
        chips = _read_chips(context, image) or 0
        total_rounds = _update_run_state(remaining_rounds, default_total)
        current_round, phase = compute_round_phase(remaining_rounds, total_rounds)
        missing_slots = _sync_board_levels(context, image)

        unlocked_slots = int(_RUN_STATE.get("unlocked_slots", 3))
        if mode_key == "score_attack" and not _RUN_STATE.get("equipped") and current_round >= 2:
            _inspect_equipped_slots(context, max_slots=unlocked_slots)
        elif missing_slots:
            _inspect_missing_slots(context, missing_slots)

        logger.info(
            "$agent.custom.action.star_card.star_card_round_decide.round_state",
            {
                "mode": mode_cn,
                "phase": phase_display_name(phase),
                "current_round": current_round,
                "total_rounds": total_rounds,
                "element": element,
                "chips": chips,
                "slots": unlocked_slots,
                "board": _format_board_summary(),
            },
        )

        refreshes_used = 0
        same_view_picks = 0
        picks_done = 0

        for _step in range(25):
            if context.tasker.stopping:
                return False

            image = _screencap(context)
            chips = _read_chips(context, image) or chips
            _sync_board_levels(context, image)
            unlocked_slots = int(_RUN_STATE.get("unlocked_slots", 3))
            equipped_map: dict[int, dict[str, Any]] = _RUN_STATE.setdefault("equipped", {})

            # 组装底部已装备卡牌（包含 🚫 失效角标实时检测）
            equipped_cards: list[EquippedCard] = []
            for idx in range(min(unlocked_slots, len(SLOT_EXPIRED_ROIS))):
                is_expired = bool(
                    _match_template(context, image, EXPIRED_BADGE_TEMPLATE, SLOT_EXPIRED_ROIS[idx], threshold=0.68)
                )
                info = equipped_map.get(idx)
                if info and info.get("name"):
                    equipped_cards.append(
                        EquippedCard(
                            slot_idx=idx,
                            name=str(info["name"]),
                            level=int(info.get("level", 1) or 1),
                            expired=is_expired,
                        )
                    )
                elif is_expired:
                    equipped_cards.append(EquippedCard(slot_idx=idx, name="未知失效牌", level=1, expired=True))

            # 组装左侧三大升级费用与位置映射
            upgrade_entries = _scan_upgrades(context, image)
            upgrade_costs = {e["kind"]: int(e["cost"]) for e in upgrade_entries}
            upgrade_bands = {e["kind"]: e["band"] for e in upgrade_entries}
            unlocked_slots = _infer_unlocked_slots_from_cost(upgrade_costs.get("slot"))

            # 组装商店当前候选牌（已持有未失效且 < Lv.8 的牌强制视为可升级，防止漏检箭头导致重复占位）
            active_upgradable_names = {
                c.name for c in equipped_cards if not c.expired and c.name and int(c.level) < 8
            }
            card_name_results = _ocr_region(context, image, [340, 330, 600, 65])
            shop_cards: list[ShopCard] = []
            for r in card_name_results:
                name = _clean_card_name(r.text)
                if len(name) < 2 or "刷新" in name:
                    continue
                x, y, w, h = r.box
                arrow_roi = [max(0, x + w - 25), max(0, y - 185), 60, 65]
                has_arrow = bool(
                    _match_template(context, image, UPGRADE_ARROW_TEMPLATE, arrow_roi, threshold=0.65)
                )
                if not has_arrow and name in active_upgradable_names:
                    has_arrow = True
                shop_cards.append(ShopCard(name=name, has_arrow=has_arrow, box=list(r.box)))

            refresh_left, refresh_cost, refresh_box = _parse_refresh_info(context, image)

            state = GameState(
                mode=state_mode,
                element=element,
                round_num=current_round,
                total_rounds=total_rounds,
                chips=int(chips),
                max_slots=unlocked_slots,
                equipped_cards=equipped_cards,
                shop_cards=shop_cards,
                refresh_left=refresh_left,
                refresh_cost=refresh_cost,
                upgrade_costs=upgrade_costs,
                same_view_picks=same_view_picks,
                refreshes_used=refreshes_used,
                run_id=str(_RUN_STATE.get("run_id", "")),
                stage_name=str(_RUN_STATE.get("stage_name") or ""),
            )

            t0 = time.perf_counter()
            decision = rule_decide(state, config)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            meta_info = {
                "engine": "rule",
                "mode": "star_card",
                "latency_ms": latency_ms,
                "reason": decision.reason,
            }
            _append_decision_log(state, decision, meta_info)
            logger.info(
                "$agent.custom.action.star_card.star_card_round_decide.decision",
                {
                    "mode": mode_cn,
                    "round": current_round,
                    "action": decision.action,
                    "target": decision.target,
                    "delete_slot": decision.delete_slot_idx,
                    "reason": decision.reason,
                },
            )

            if decision.action == "restart":
                _click_pause_button(context, image)
                time.sleep(0.6)
                return True

            if decision.action == "sell_expired" and decision.delete_slot_idx is not None:
                _delete_slot_card(context, decision.delete_slot_idx, action_delay_s)
                continue

            if decision.action == "buy_upgrade" and decision.target in upgrade_bands:
                kind = str(decision.target)
                _click_box(context, upgrade_bands[kind])
                chips = max(0, chips - upgrade_costs.get(kind, 0))
                if kind == "slot":
                    _RUN_STATE["unlocked_slots"] = min(6, int(_RUN_STATE.get("unlocked_slots", 3)) + 1)
                    logger.info(
                        "$agent.custom.action.star_card.star_card_round_decide.slot_updated",
                        {"slots": _RUN_STATE["unlocked_slots"]},
                    )
                time.sleep(action_delay_s)
                continue

            if decision.action in {"pick_card", "replace_card"} and decision.target:
                target_card = next((c for c in shop_cards if c.name == str(decision.target)), None)
                if target_card is None or not target_card.box:
                    break

                if decision.action == "replace_card" and decision.delete_slot_idx is not None:
                    _delete_slot_card(context, decision.delete_slot_idx, action_delay_s)

                x, y, w, h = target_card.box
                _click(context, x + w // 2, max(180, y - 65))
                picks_done += 1
                same_view_picks += 1

                time.sleep(0.45)
                confirm_img = _screencap(context)
                confirm_btns = _ocr_region(context, confirm_img, [640, 575, 260, 105])
                confirm_target = next((r for r in confirm_btns if "选择" in r.text), None)
                back_btns = _ocr_region(context, confirm_img, [380, 575, 260, 105])
                back_target = next((r for r in back_btns if "返回" in r.text), None)
                clicked_confirm = False
                if confirm_target is not None:
                    _click_box(context, confirm_target.box)
                    clicked_confirm = True
                elif back_target is not None:
                    _click(context, 772, 632)
                    clicked_confirm = True

                # 检测选牌确认弹窗是否卡死（如槽位已满导致「选择」按钮灰显无法关闭）
                if clicked_confirm:
                    time.sleep(0.45)
                    after_img = _screencap(context)
                    after_confirm = _ocr_region(context, after_img, [640, 575, 260, 105])
                    after_back = _ocr_region(context, after_img, [380, 575, 260, 105])
                    still_confirm = any("选择" in r.text for r in after_confirm)
                    still_back = next((r for r in after_back if "返回" in r.text), None)
                    if still_confirm and still_back is not None:
                        logger.warning(
                            "$agent.custom.action.star_card.star_card_round_decide.confirm_popup_stuck",
                            {"card_name": target_card.name},
                        )
                        _click_box(context, still_back.box)
                        time.sleep(0.45)
                        _inspect_equipped_slots(context, max_slots=unlocked_slots)
                        continue

                if target_card.has_arrow:
                    matched_existing = False
                    for info in equipped_map.values():
                        if info.get("name") == target_card.name or target_card.name in str(info.get("name", "")):
                            info["level"] = int(info.get("level", 1)) + 1
                            matched_existing = True
                            break
                    if not matched_existing:
                        free_idx = next((i for i in range(unlocked_slots) if i not in equipped_map), None)
                        if free_idx is not None:
                            equipped_map[free_idx] = {"name": target_card.name, "level": 1}
                else:
                    free_idx = next((i for i in range(unlocked_slots) if i not in equipped_map), None)
                    if free_idx is not None:
                        equipped_map[free_idx] = {"name": target_card.name, "level": 1}

                time.sleep(action_delay_s)
                continue

            if decision.action == "refresh" and refresh_box is not None:
                _click_box(context, refresh_box)
                refreshes_used += 1
                same_view_picks = 0
                chips = max(0, chips - refresh_cost)
                time.sleep(refresh_delay_s)
                continue

            # start_round
            break

        # 点击「回合开始」或「继续对局」
        if context.tasker.stopping:
            return False
        final_img = _screencap(context)
        target = None
        if any("继续" in kw for kw in start_keywords):
            win_btns = _ocr_region(context, final_img, [800, 120, 460, 560])
            target = next((r for r in win_btns if "继续" in r.text), None)
        if target is None:
            start_btns = _ocr_region(context, final_img, [1020, 620, 250, 95])
            target = next(
                (r for r in start_btns if any(kw in r.text for kw in start_keywords)),
                None,
            )
        if target is not None:
            _click_box(context, target.box)
        else:
            _click(context, 1150, 670)
        btn_label = "继续对局" if any("继续" in kw for kw in start_keywords) else "回合开始"
        logger.info(
            "$agent.custom.action.star_card.star_card_round_decide.click_next",
            {
                "mode": mode_cn,
                "button": btn_label,
                "picks": picks_done,
                "refreshes": refreshes_used,
            },
        )
        time.sleep(0.6)
        return True


def _rgb_to_hsv_opencv_scale(crop: Any) -> Any:
    """将 BGR uint8 图像转为 OpenCV H(0..179), S(0..255), V(0..255) 三通道。"""
    try:
        import cv2  # type: ignore[import-not-found]

        return cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    except Exception:
        pass

    import numpy as np  # type: ignore[import-not-found]

    arr = crop.astype("float32") / 255.0
    b, g, r = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-6
    mr = mask & (cmax == r)
    mg = mask & (cmax == g)
    mb = mask & (cmax == b)
    h[mr] = (60.0 * (((g[mr] - b[mr]) / delta[mr]) % 6.0))
    h[mg] = (60.0 * (((b[mg] - r[mg]) / delta[mg]) + 2.0))
    h[mb] = (60.0 * (((r[mb] - g[mb]) / delta[mb]) + 4.0))
    h_cv = (h / 2.0).astype("uint8")

    s = np.zeros_like(cmax)
    nz = cmax > 1e-6
    s[nz] = delta[nz] / cmax[nz]
    s_cv = (s * 255.0).astype("uint8")
    v_cv = (cmax * 255.0).astype("uint8")
    return np.stack([h_cv, s_cv, v_cv], axis=-1)


def detect_contract_element(
    image: Any,
    col_roi: list[int],
    ocr_text: str,
    config: dict[str, Any],
    reveal_box: list[int] | None = None,
) -> str:
    """结合 OCR 文本与条件图标 ROI 的 HSV 颜色分布判定合约属性（fire/wind/water/generic）。"""
    text = ocr_text or ""
    # 1. 纯筹码/无揭示条件的合约优先判定为通用类
    if "揭示" not in text and "筹码" in text:
        return "generic"

    # 2. 若 OCR 明确含有某属性关键词则直接命中
    pools = config.get("element_pools", {}) or {}
    for el_name in ("fire", "water", "wind"):
        kws = (pools.get(el_name) or {}).get("element_keywords") or []
        if any(kw and kw in text for kw in kws):
            return el_name

    # 3. 精确裁剪条件行内白底上的属性图标区域，避开顶部红色/粉色/蓝色回合星徽装饰
    if image is None or not hasattr(image, "shape") or len(getattr(image, "shape", ())) < 3:
        return "generic"
    try:
        ih, iw = int(image.shape[0]), int(image.shape[1])
        x, y, w, h = [int(v) for v in col_roi]
        rx1 = rx2 = ry1 = ry2 = 0
        if reveal_box and len(reveal_box) == 4:
            tx, ty, tw, th = [int(v) for v in reveal_box]
            rx1 = max(x + 45, tx + tw - 4)
            rx2 = min(iw, min(x + w - 45, tx + tw + 48))
            ry1 = max(0, ty - 6)
            ry2 = min(ih, ty + th + 6)
        if rx2 - rx1 < 16 or ry2 - ry1 < 12:
            # 兜底：白底条件文字行（1280×720 下位于星徽下方 y=308、进度条上方 y=346）
            rx1 = max(0, x + 45)
            rx2 = min(iw, x + max(46, w - 45))
            ry1 = max(0, y + 148)
            ry2 = min(ih, y + 186)
        if rx2 <= rx1 or ry2 <= ry1:
            return "generic"
        crop = image[ry1:ry2, rx1:rx2]
        hsv = _rgb_to_hsv_opencv_scale(crop)
        h_ch = hsv[..., 0]
        s_ch = hsv[..., 1]
        v_ch = hsv[..., 2]
        vivid = (s_ch >= 80) & (v_ch >= 80)
        counts = {
            "fire": int((((h_ch <= 15) | (h_ch >= 168)) & vivid).sum()),
            "wind": int((((h_ch >= 35) & (h_ch <= 85)) & vivid).sum()),
            "water": int((((h_ch >= 90) & (h_ch <= 135)) & vivid).sum()),
        }
        ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        top_el, top_cnt = ranked[0]
        second_cnt = ranked[1][1]
        if top_cnt >= 35 and top_cnt >= second_cnt * 1.4:
            return top_el
    except Exception:
        pass
    return "generic"


def _choose_contract_by_rule(
    contracts: list[dict[str, Any]],
    chips: int | None,
    active_element: str,
    config: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """过滤异属性合约后，使用纯规则引擎选择最优合约索引。"""
    legal_contracts, all_off_element = filter_legal_contracts(contracts, active_element)
    legal_indices = sorted(int(c["idx"]) for c in legal_contracts)

    if not legal_contracts:
        return 0, {
            "engine": "rule",
            "legal_indices": legal_indices,
            "all_off_element": all_off_element,
            "reason": "无候选合约，默认选第1项",
        }

    if all_off_element:
        ranked = sorted(
            legal_contracts,
            key=lambda c: (
                int(c.get("turn_limit", 99) or 99),
                -score_contract_card(str(c.get("text", "")), chips, active_element, config)[0],
            ),
        )
        chosen = ranked[0]
        best_idx = int(chosen["idx"])
        reason = (
            f"全部合约均为异属性，止损选择周期最短的合约{best_idx + 1}"
            f"({chosen.get('turn_limit', '?')}回合)"
        )
    else:
        best_idx = int(legal_contracts[0]["idx"])
        best_score = -99999.0
        best_note = ""
        for c in legal_contracts:
            total_score, _diff, _reward, note = score_contract_card(
                str(c.get("text", "")), chips, active_element, config
            )
            if total_score > best_score:
                best_score = total_score
                best_idx = int(c["idx"])
                best_note = note
        reason = f"规则选择合约{best_idx + 1}（总分 {best_score:.1f}，{best_note}）"

    return best_idx, {
        "engine": "rule",
        "legal_indices": legal_indices,
        "all_off_element": all_off_element,
        "reason": reason,
    }


@AgentServer.custom_action("star_card_select_contract")
class StarCardSelectContract(CustomAction):
    """签署合约界面：先识别合约属性并过滤异属性，再按白名单规则决策后点击下方「签署」。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _resolve_merged_params(context, argv)
        enable_auto_restart = _to_bool(params.get("enable_auto_restart"), True)
        mode = resolve_mode(enable_auto_restart)
        config = _load_config(context)
        element = resolve_element(config, _RUN_STATE.get("stage_name"))

        image = _screencap(context)
        chips = _read_chips(context, image)
        columns = [
            [140, 160, 320, 410],
            [480, 160, 320, 410],
            [820, 160, 320, 410],
        ]

        contracts: list[dict[str, Any]] = []
        for idx, roi in enumerate(columns):
            items = _ocr_region(context, image, roi)
            text = " ".join(r.text for r in items)
            reveal_box: list[int] | None = None
            rev_item = next((r for r in items if "揭示" in r.text), None)
            if rev_item is not None and getattr(rev_item, "box", None) and len(rev_item.box) == 4:
                same_line = [
                    r.box
                    for r in items
                    if getattr(r, "box", None)
                    and len(r.box) == 4
                    and abs(int(r.box[1]) - int(rev_item.box[1])) <= 18
                ]
                if same_line:
                    lx1 = min(int(b[0]) for b in same_line)
                    ly1 = min(int(b[1]) for b in same_line)
                    lx2 = max(int(b[0]) + int(b[2]) for b in same_line)
                    ly2 = max(int(b[1]) + int(b[3]) for b in same_line)
                    reveal_box = [lx1, ly1, max(1, lx2 - lx1), max(1, ly2 - ly1)]
            detected_el = detect_contract_element(image, roi, text, config, reveal_box=reveal_box)
            m_rounds = re.search(r"(\d+)\s*回合内", text)
            turn_limit = max(1, int(m_rounds.group(1))) if m_rounds else 2
            contracts.append(
                {
                    "idx": idx,
                    "text": text,
                    "element": detected_el,
                    "turn_limit": turn_limit,
                    "roi": roi,
                }
            )
            logger.info(
                "$agent.custom.action.star_card.star_card_select_contract.contract",
                {
                    "mode": mode_display_name(mode),
                    "contract": idx + 1,
                    "element": detected_el,
                    "turn_limit": turn_limit,
                    "text": text[:40],
                },
            )

        best_idx, meta = _choose_contract_by_rule(contracts, chips, element, config)
        target_roi = columns[best_idx]
        logger.info(
            "$agent.custom.action.star_card.star_card_select_contract.selected",
            {
                "mode": mode_display_name(mode),
                "engine": meta.get("engine", "rule"),
                "contract": best_idx + 1,
                "legal_indices": meta.get("legal_indices"),
                "all_off_element": meta.get("all_off_element"),
                "reason": meta.get("reason", ""),
            },
        )
        _click_box(context, target_roi)

        time.sleep(0.45)
        confirm_img = _screencap(context)
        sign_btns = _ocr_region(context, confirm_img, [120, 505, 1040, 115])
        sign_target = next((r for r in sign_btns if "签署" in r.text), None)
        if sign_target is not None:
            _click_box(context, sign_target.box)
            logger.info("$agent.custom.action.star_card.star_card_select_contract.sign")
        else:
            fallback_x = target_roi[0] + target_roi[2] // 2
            _click(context, fallback_x, 562)
            logger.info(
                "$agent.custom.action.star_card.star_card_select_contract.sign_fallback",
                {"x": fallback_x, "y": 562},
            )

        time.sleep(0.8)
        return True


@AgentServer.custom_action("star_card_confirm_pick")
class StarCardConfirmPick(CustomAction):
    """确认选牌弹窗防死锁：尝试点击「选择」，若弹窗仍未关闭（按钮灰显/满槽），立即点击「返回」。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        del argv
        image = _screencap(context)
        confirm_btns = _ocr_region(context, image, [640, 575, 260, 105])
        confirm_target = next((r for r in confirm_btns if "选择" in r.text), None)
        if confirm_target is not None:
            _click_box(context, confirm_target.box)
        else:
            _click(context, 772, 632)
        time.sleep(0.45)

        after_img = _screencap(context)
        after_confirm = _ocr_region(context, after_img, [640, 575, 260, 105])
        after_back = _ocr_region(context, after_img, [380, 575, 260, 105])
        still_confirm = any("选择" in r.text for r in after_confirm)
        still_back = next((r for r in after_back if "返回" in r.text), None)
        if still_confirm and still_back is not None:
            logger.warning("$agent.custom.action.star_card.star_card_confirm_pick.stuck")
            _click_box(context, still_back.box)
            time.sleep(0.45)
        return True


@AgentServer.custom_action("star_card_confirm_skip_pick")
class StarCardConfirmSkipPick(CustomAction):
    """跳过选牌弹窗：勾选「今日不再提示」后点击「确认」。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        image = _screencap(context)
        tip_items = _ocr_region(context, image, [520, 390, 280, 75])
        tip_target = next((r for r in tip_items if "今日" in r.text), None)
        if tip_target is not None:
            tx, ty, tw, th = tip_target.box
            if 595 <= tx <= 630:
                _click(context, max(578, min(594, tx - 23)), ty + th // 2)
            else:
                _click(context, 586, 420)
        else:
            _click(context, 586, 420)
        logger.info("$agent.custom.action.star_card.star_card_confirm_skip_pick.disable_today")
        time.sleep(0.3)

        confirm_img = _screencap(context)
        confirm_btns = _ocr_region(context, confirm_img, [640, 455, 280, 100])
        confirm_target = next((r for r in confirm_btns if "确认" in r.text), None)
        if confirm_target is not None:
            _click_box(context, confirm_target.box)
        else:
            _click(context, 782, 512)
        logger.info("$agent.custom.action.star_card.star_card_confirm_skip_pick.confirm")
        time.sleep(0.5)
        return True


@AgentServer.custom_action("star_card_handle_win_prompt")
class StarCardHandleWinPrompt(CustomAction):
    """右侧出现「你赢了 / 继续对局」时按双模式分流处理。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _resolve_merged_params(context, argv)
        enable_auto_restart = _to_bool(params.get("enable_auto_restart"), True)
        mode = resolve_mode(enable_auto_restart)
        config = _load_config(context)
        click_continue = should_click_continue_on_win(mode, config)

        image = _screencap(context)
        roi = [800, 120, 460, 560]
        items = _ocr_region(context, image, roi)

        if click_continue:
            # 达标后商店仍可正常升级/买牌/刷新；先执行完回合准备决策，再点击「继续对局」
            logger.info(
                "$agent.custom.action.star_card.star_card_handle_win_prompt.continue",
                {"mode": mode_display_name(mode)},
            )
            return StarCardRoundDecide().run_round_prep(
                context,
                enable_auto_restart,
                start_keywords=("继续对局", "继续", "回合", "开始"),
            )

        target = next((r for r in items if "你赢了" in r.text or "赢了" in r.text), None)
        if target is not None:
            _click_box(context, target.box)
            logger.info(
                "$agent.custom.action.star_card.star_card_handle_win_prompt.settle",
                {"mode": mode_display_name(mode)},
            )
            time.sleep(0.8)
            return True
        logger.warning(
            "$agent.custom.action.star_card.star_card_handle_win_prompt.not_found",
            {"mode": mode_display_name(mode)},
        )
        return False
