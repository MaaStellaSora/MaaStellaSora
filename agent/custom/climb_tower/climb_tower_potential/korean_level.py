import re

from .context import MAX_POTENTIAL_LEVEL
from .interactor import PotentialInteractor
from utils import logger as logger_module

logger = logger_module.get_logger(__name__)


# 第一组是基础等级，第二组是加成。OCR 会把加号读成 4 或 t，也可能漏掉。
_LEVEL = re.compile(r"([1-9])(?:[+4t]?([1-9]))?")


def parse_korean_level(text: str, width: int) -> tuple[int, int]:
    """读取基础等级，忽略额外加成。读数不完整或有歧义时返回 (-1, -1)。"""
    unknown = (-1, -1)
    text = "".join(text.split())
    body = text.removeprefix("레벨")
    if not body or body[0] not in "123456789":
        return unknown

    old = int(body[0])
    if old > MAX_POTENTIAL_LEVEL:
        return unknown

    indicator_chars = "ê»ㅅ※"
    suffix_chars = "'%스소" + indicator_chars
    parts = re.split(r"→|->|↓" if width >= 90 and body != text else r"→|->", body)
    if len(parts) == 2:
        left = _LEVEL.fullmatch(parts[0])
        right = _LEVEL.fullmatch(parts[1].removeprefix("레벨").rstrip(suffix_chars))
        if left and right and old < int(right[1]) <= MAX_POTENTIAL_LEVEL:
            return old, int(right[1])
        return unknown
    if len(parts) != 1:
        return unknown

    if len(body) == 1 or width < 90:
        # 前缀丢失后，窄框内的「34」既可能是 3+4，也可能是分框的 3→4。
        if body == text and re.fullmatch(r"[1-9]{2}", body) and old < int(body[1]) <= MAX_POTENTIAL_LEVEL:
            return unknown
        return (0, old) if _LEVEL.fullmatch(body) else unknown

    # 宽行是强化。实机见过箭头漏识或误读为 0、大等符号，行末还可能混入韩文。
    # 按原字符逐处尝试分隔，只有两边加成一致且新等级唯一时才接受。
    line = body.rstrip(suffix_chars if body != text else indicator_chars)
    candidates = set()
    for i in range(1, len(line)):
        left = line[:i]
        if left.endswith("0") or (body != text and left.endswith("大")):
            left = left[:-1]
        before, after = _LEVEL.fullmatch(left), _LEVEL.fullmatch(line[i:])
        if before and after and before[2] == after[2]:
            new = int(after[1])
            if old < new <= MAX_POTENTIAL_LEVEL:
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
