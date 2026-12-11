"""普通FDA独立配置；数值对应Core参数，保留有效范围长度适配。"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class FdaConfig:
    minimum_modulation: float = 7.
    frequency_mode: int = 0
    fringe_mode: int = 2
    prefilter: int = 0
    gap_threshold_percent: float = 10.
    phase_threshold_percent: float = 10.
    connection_type: int = 0
    minimum_region_size: int = 1
    maximum_region_size: int = 0x7fffffff
    scan_direction: int = 1
    window_length: int | None = None
    total_frames: int | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.minimum_modulation) or not 0 <= self.minimum_modulation <= 100:
            raise ValueError('FDA调制度必须在0～100之间。')
        if self.frequency_mode not in (0, 1) or self.fringe_mode not in (-1, 1, 2, 3, 4, 5):
            raise ValueError('FDA频段或条纹级次模式无效。')
        if self.prefilter not in (-1, 0, 1, 2) or self.connection_type not in (0, 1) or self.scan_direction not in (-1, 1):
            raise ValueError('FDA预滤波、连接方式或扫描方向无效。')
        thresholds = (self.gap_threshold_percent, self.phase_threshold_percent)
        if not all(np.isfinite(t) and 0 < t <= 100 for t in thresholds):
            raise ValueError('FDA连接门限必须大于0且不超过100%。')
        if self.minimum_region_size < 1 or self.maximum_region_size < self.minimum_region_size:
            raise ValueError('FDA连接区域大小无效。')
        if self.window_length is not None and self.window_length < 10:
            raise ValueError('FDA分析窗口至少需要10点。')
        if self.total_frames is not None and self.total_frames < 10:
            raise ValueError('FDA总扫描长度至少需要10帧。')
