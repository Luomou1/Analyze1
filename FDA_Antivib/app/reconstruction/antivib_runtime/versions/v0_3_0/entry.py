"""在冻结轨迹与初始高度上交叉拟合光程响应。"""

from dataclasses import dataclass

import numpy as np

from app.reconstruction.antivib_runtime.adaptive import AdaptiveFit
from app.reconstruction.antivib_runtime.versions.v0_2_0.candidate import improve
from app.reconstruction.antivib_runtime.versions.v0_2_0.entry import VersionResult
from app.reconstruction.antivib_runtime.versions.v0_3_0.response_fit import Array, Mask, fit
from app.reconstruction.lg_core.model import Kernel


@dataclass(frozen=True, slots=True)
class ResponseResult:
    reconstruction: VersionResult
    calibrated: bool
    peak_response_change: float
    outside_height_domain_count: int


def compute(cube: Array, step: float, training: Mask, kernel: Kernel, original: AdaptiveFit,
            *, start: float = 0.) -> ResponseResult:
    """仅在互斥空间分区有数据时应用新响应，保留原物理输出点。"""
    raw = cube.reshape(-1, cube.shape[-1]).astype(float)
    front = improve(raw, step, training, kernel, original.recovered.positions, original.recovered.heights,
                    original.coefficients, kind='shot_backend_dc')
    upper = (raw.shape[1] - 1)*step - .5
    valid = ((raw.max(axis=1) < 4095) & (raw.std(axis=1) > 80) & (front.heights > .5) & (front.heights < upper))
    height = np.where(valid, front.heights, np.nan)
    count = int(valid.sum())
    peak, rejected = 0., 0
    if count >= 2:
        bank = training[valid]
        if not bank.any() or bank.all():
            # 小网格或稀疏有效区可能全部落在同一块，按原有效像素顺序交替分区。
            bank = np.arange(count)%2 == 0
        pixels, seed = raw[valid], front.heights[valid]
        active = np.ones(raw.shape[1], dtype=bool)
        result = seed.copy()
        base_wave = front.wave(front.wave.x)
        for calibration in (bank, ~bank):
            fitted = fit(pixels, front.positions, front.wave, front.law, front.background,
                         calibration, active, seed=seed, constrained=True)
            target = ~calibration
            admissible = np.isfinite(fitted.height) & (fitted.height > .5) & (fitted.height < upper)
            # 新局部解离开原支持域时保留该点的可用初值，避免通过删点改变输出掩膜。
            result[target] = np.where(admissible, fitted.height, seed[target])
            rejected += int(np.count_nonzero(~admissible))
            peak = max(peak, float(np.max(np.abs(fitted.wave(front.wave.x)-base_wave))))
        height[valid] = result
    reconstruction = VersionResult(height.reshape(cube.shape[:2])+start, front.positions+start,
                                   front.coefficients, front.background, front.law.intercept, front.law.slope)
    return ResponseResult(reconstruction, count >= 2, peak, rejected)
