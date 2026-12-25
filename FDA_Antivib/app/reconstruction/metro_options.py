"""Metro 算法的冻结参数；与原有重建选项分别保存。"""
from dataclasses import dataclass

from app.reconstruction.high2g_new_config import High2GNewConfig


@dataclass(frozen=True, slots=True)
class MetroOptions:
    frontend: High2GNewConfig = High2GNewConfig()

    @property
    def modulation_percent(self) -> float:
        return self.frontend.modulation_percent
