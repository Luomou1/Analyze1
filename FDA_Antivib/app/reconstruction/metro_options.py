"""Metro 算法的冻结参数；与原有重建选项分别保存。"""
from dataclasses import dataclass

from app.reconstruction.high2g_new_config import High2GNewConfig


@dataclass(frozen=True, slots=True)
class MetroOptions:
    frontend: High2GNewConfig = High2GNewConfig()
    model_iterations: int = 11
    model_candidates: int = 2000
    model_adjust_amplitude: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.model_iterations <= 11 or self.model_candidates < 8:
            raise ValueError('ModelFit 迭代次数须为1～11，代表像素目标至少8。')

    @property
    def modulation_percent(self) -> float:
        return self.frontend.modulation_percent
