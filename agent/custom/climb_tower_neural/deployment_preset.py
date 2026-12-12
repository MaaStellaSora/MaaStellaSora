"""The complete user target vector used by live inference."""
from dataclasses import dataclass

from .critic.rules import MAX_POTENTIAL_LEVEL
from .critic.vendor.stella_sim import INITIAL_POOL_LENGTHS


@dataclass(frozen=True, slots=True)
class DeploymentPreset:
    name: str
    pools: tuple

    def __post_init__(self):
        pools = tuple(tuple(row) for row in self.pools)
        if tuple(map(len, pools)) != INITIAL_POOL_LENGTHS:
            raise ValueError("实机预设需要全部36个普通目标槽位，包括零目标。")
        if any(type(value) is not int or not 0 <= value <= MAX_POTENTIAL_LEVEL
               for row in pools for value in row):
            raise ValueError(f"实机目标等级须为0至{MAX_POTENTIAL_LEVEL}的整数。")
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("实机预设需要名称。")
        object.__setattr__(self, "pools", pools)

    @property
    def total(self) -> int:
        return sum(map(sum, self.pools))
