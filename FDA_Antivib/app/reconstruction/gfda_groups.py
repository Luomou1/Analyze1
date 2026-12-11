"""用有重叠空间覆盖的参考组补充包络可观测性，保持相同帧对与GFDA相位方法。"""
from collections.abc import Callable
from typing import Final

import numpy as np

from app.reconstruction.gfda_calibration import Calibration
from app.reconstruction.gfda_phase import GfdaError,GfdaUnsupportedMotion,PairEstimate

GROUP_PHASE_SPACING: Final = np.pi/4
MIN_GROUPS: Final = 2
RELATIVE_PHASE_SPREAD: Final = .1
ABSOLUTE_PHASE_SPREAD: Final = .03


def recover_phase(frame: int, low: int, high: int, nominal_phase: float,
                  calibration: Calibration,
                  pair: Callable[[int,float],PairEstimate]) -> PairEstimate:
    """中心估计失败后，至少两个偏移组通过方向门禁且校正相位一致才接受。"""
    extent = int(np.floor(calibration.phase_half_width/GROUP_PHASE_SPACING))
    candidates: list[tuple[float,PairEstimate]] = []
    maximum_offset = min(calibration.radius,calibration.phase_half_width/nominal_phase)
    integer_extent = int(np.floor(maximum_offset))
    # 原标定整数参考组与相位π/4网格都检查，避免稀疏网格漏过可观测的窄区间。
    offsets = sorted(set(index*GROUP_PHASE_SPACING/nominal_phase for index in range(-extent,extent+1))
                     | set(float(index) for index in range(-integer_extent,integer_extent+1)))
    for offset in offsets:
        group = frame+offset
        if offset == 0 or abs(offset) > maximum_offset or not low <= group <= high:
            continue
        try:
            estimate = pair(frame,group)
        except GfdaUnsupportedMotion:
            raise
        except GfdaError:
            continue
        # C(offset)是偏移组/中心组的估计比值；分数偏移只插值标定系数，不插值强度。
        factor = float(np.interp(offset,np.arange(-calibration.radius,calibration.radius+1),
                                 calibration.coefficients))
        candidates.append((estimate.phase_rad/factor,estimate))
    if len(candidates) < MIN_GROUPS:
        raise GfdaError('相邻参考组没有足够的共同方向观测，不能恢复该帧对。')
    phases = np.array([value for value,_ in candidates])
    scores = np.array([estimate.confidence for _,estimate in candidates])
    phase = float(np.average(phases,weights=scores))
    tolerance = max(ABSOLUTE_PHASE_SPREAD,abs(phase)*RELATIVE_PHASE_SPREAD)
    if np.any(np.sign(phases) != np.sign(phase)) or np.ptp(phases) > tolerance:
        raise GfdaError('相邻参考组的相位分支或校正后位移不一致，不能判定运动。')
    return PairEstimate(phase,min(estimate.pixel_count for _,estimate in candidates),
                        max(estimate.condition for _,estimate in candidates),
                        max(estimate.relative_residual for _,estimate in candidates),
                        min(estimate.confidence for _,estimate in candidates))
