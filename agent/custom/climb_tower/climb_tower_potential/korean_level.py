import re

from .context import MAX_POTENTIAL_LEVEL
from .interactor import PotentialInteractor
from utils import logger as logger_module

logger = logger_module.get_logger(__name__)


def _bonus(digits: str) -> int | None:
    """无加成为 0；加成前多出的 4 是 OCR 误读的加号。"""
    if not digits:
        return 0
    match = re.fullmatch(r"4?([1-9])", digits)
    return int(match[1]) if match else None


def parse_korean_level(text: str, width: int) -> tuple[int, int]:
    """读取基础等级，忽略额外加成；读数不完整或有歧义时返回 (-1, -1)。"""
    unknown = (-1, -1)
    text = "".join(text.split())
    body = text.removeprefix("레벨")
    if not body or body[0] not in "123456789":
        return unknown

    old = int(body[0])
    if old > MAX_POTENTIAL_LEVEL:
        return unknown

    # 例如「341」依次匹配基础等级 3、误读成 4 的加号和加成 1。加号也可能被读成 t 或完全漏掉。
    level_with_bonus = r"([1-9])(?:[+4t]?[1-9])?"
    parts = re.split(r"→|->", body)
    if len(parts) == 2:
        left = re.fullmatch(level_with_bonus, parts[0])
        right = re.fullmatch(level_with_bonus, parts[1].removeprefix("레벨").rstrip("'%스소"))
        if left and right and old < int(right[1]) <= MAX_POTENTIAL_LEVEL:
            return old, int(right[1])
        return unknown
    if len(parts) != 1:
        return unknown

    single = re.fullmatch(level_with_bonus, body)
    if len(body) == 1 or width < 90:
        # 前缀丢失后，窄框内的「34」既可能是 3+4，也可能是分框的 3→4。
        if body == text and re.fullmatch(r"[1-9]{2}", body) and old < int(body[1]) <= MAX_POTENTIAL_LEVEL:
            return unknown
        return (0, old) if single else unknown
    if single and "+" in body:
        return unknown  # 宽行只读到一侧的「等级+加成」，不能把加成解释为新等级。

    # 宽行是强化。实机见过箭头漏识或误读为 0、大等符号，行末还可能混入韩文。
    # 只接受样本里出现过的误字，避免从技能说明中拼出等级。
    if body == text:
        numeric_part = body
        allowed = r"[0-9+t]+"
    else:
        numeric_part = body.rstrip("'%스소")
        allowed = r"[0-9+t大]+"
    if not re.fullmatch(allowed, numeric_part):
        return unknown
    digits = "".join(re.findall(r"[0-9]", numeric_part))
    candidates = set()
    for i in range(1, len(digits)):
        new = int(digits[i])
        if old < new <= MAX_POTENTIAL_LEVEL:
            before = _bonus(digits[1:i].removesuffix("0"))
            after = _bonus(digits[i + 1:])
            if before is not None and before == after:
                candidates.add(new)
    return (old, candidates.pop()) if len(candidates) == 1 else unknown


class KoreanPotentialInteractor(PotentialInteractor):
    def get_potential_level(self, roi: list[int]) -> tuple[int, int]:
        rows = self._recognize("星塔_节点_选择潜能_识别潜能等级_agent", roi=roi)
        texts = [r.text for r in sorted(rows, key=lambda r: r.box[0])]
        if rows:
            width = max(r.box[0] + r.box[2] for r in rows) - min(r.box[0] for r in rows)
            levels = parse_korean_level("".join(texts), width)
            if levels != (-1, -1):
                return levels
        logger.warning(
            "$agent.custom.reco.climb_tower_potential.interactor._parse_level_text.potential_level_parse_failed",
            {"texts": texts},
        )
        return -1, -1
