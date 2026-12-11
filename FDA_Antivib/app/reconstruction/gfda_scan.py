"""从空间条纹估计共同扫描运动，保持原厂参考组偏移标定的方向约定。"""
from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.gfda_calibration import Calibration, load_calibration
from app.reconstruction.gfda_phase import GfdaError, GfdaUnsupportedMotion, MIN_PIXELS, PHASE_MARGIN, PairEstimate, estimate_pair
from app.reconstruction.gfda_groups import recover_phase

FloatArray = NDArray[np.float64]
MAX_REFERENCE_PIXELS: Final = 50_000
BOUNDARY_PHASE_SPAN: Final = 5*np.pi
REFERENCE_PHASE_HALF_WIDTH: Final = 1.5*np.pi
MIN_CALIBRATION_PAIRS: Final = 5
NOMINAL_PHASE_MARGIN: Final = .05


@dataclass(frozen=True, slots=True)
class ScanEstimate:
    raw_positions: FloatArray
    positions: FloatArray
    phase: FloatArray
    confidence: FloatArray
    counts: NDArray[np.int64]
    residual: FloatArray
    reference_range: tuple[int, int]
    calibration: Calibration


def estimate_scan(cube: FloatArray, initial_heights: FloatArray, valid: NDArray[np.bool_],
                  step_um: float, carrier: float, start_um: float,
                  calibration_path: str | Path | None = None,
                  progress: Callable[[int], None] | None = None, *,
                  phase_reference_um: FloatArray | None = None,
                  boundary_frames: int | None = None,
                  minimum_calibration_radius: int | None = None,
                  smooth_positions: bool = False) -> ScanEstimate:
    """坐标含未观测尾部的名义延拓；confidence=0 明确标识，调用者检查信号覆盖。"""
    n = cube.shape[-1]
    selected = np.flatnonzero(valid.ravel() & np.isfinite(initial_heights.ravel()))
    if len(selected) < MIN_PIXELS:
        raise GfdaError("有效参考像素不足。")
    selected = selected[::max(1, int(np.ceil(len(selected)/MAX_REFERENCE_PIXELS)))]
    signals = cube.reshape(-1, n)[selected].astype(float)
    heights = initial_heights.ravel()[selected]-start_um
    phase_heights = (heights if phase_reference_um is None
                     else phase_reference_um.ravel()[selected]-start_um)
    dc = np.median(signals, axis=1)
    # 覆盖 13 点 PSI 评价的完整 [-3π/2,3π/2]，避免从窄相位带外推二次包络。
    loaded_calibration = (load_calibration(calibration_path, step_um, carrier)
                          if calibration_path is not None else None)
    half_width = (loaded_calibration.phase_half_width if loaded_calibration is not None
                  else REFERENCE_PHASE_HALF_WIDTH)
    nominal_phase = 2*carrier*step_um
    if not NOMINAL_PHASE_MARGIN < nominal_phase < np.pi-NOMINAL_PHASE_MARGIN:
        raise GfdaError("名义相位步进过小或接近/超过半周期，不支持此采样配置。")
    radius_um = half_width/(2*carrier)
    low = max(0, int(np.ceil((np.min(heights)+radius_um)/step_um-.5)))
    high = min(n-2, int(np.floor((np.max(heights)-radius_um)/step_um-.5)))
    if high-low+1 < (1 if calibration_path is not None else MIN_CALIBRATION_PAIRS):
        raise GfdaError("参考高度/空间相位覆盖不足，无法建立可靠步进标定；请提供含空间条纹的数据。")
    native_radius = max(1, int(round(BOUNDARY_PHASE_SPAN/nominal_phase)))
    if minimum_calibration_radius is not None and minimum_calibration_radius < 1:
        raise GfdaError('标定表的最小偏移半径必须为正。')
    radius = max(native_radius, minimum_calibration_radius or native_radius)

    def pair(frame: int, group: float) -> PairEstimate:
        return estimate_pair(heights, dc, signals[:, frame], signals[:, frame+1],
                             (np.clip(group, low, high)+.5)*step_um, carrier, half_width,
                             phase_reference_um=phase_heights,expected_phase=nominal_phase,
                             allow_reverse=low <= frame <= high)

    if loaded_calibration is not None:
        calibration = loaded_calibration
        radius = calibration.radius
    else:
        middle = (low+high)//2
        # 扩充偏移项时仍使用原来的中央标定帧对，避免同时改变已有系数。
        references = range(max(low, middle-native_radius), min(high, middle+native_radius)+1)
        ratios: list[list[float]] = [[] for _ in range(2*radius+1)]
        for frame in references:
            if progress:
                progress(int(50*(frame-references.start)/len(references)))
            try:
                baseline = pair(frame, frame).phase_rad
            except GfdaError:
                continue
            # 方向校正表用正向参考生成；倒退/近零的比值会放大模型误差，不能作分母。
            if baseline <= PHASE_MARGIN:
                continue
            for index, offset in enumerate(range(-radius, radius+1)):
                try:
                    offset_phase = pair(frame, frame+offset).phase_rad
                    if offset_phase > PHASE_MARGIN:
                        ratios[index].append(offset_phase/baseline)
                except GfdaError:
                    continue
        if any(len(values) < MIN_CALIBRATION_PAIRS for values in ratios):
            raise GfdaError("有效参考帧不足以生成边界校正表。")
        coefficients = np.array([np.mean(values) for values in ratios])
        calibration = Calibration(coefficients, step_um, carrier, half_width, '本次扫描内存标定')
        calibration.validate()
    # 观测扩展与标定表半径独立；请求的外侧偏移必须有标定项覆盖。
    extension = radius if boundary_frames is None else boundary_frames
    phase = np.full(n-1, nominal_phase)
    confidence, residual = np.zeros(n-1), np.full(n-1, np.nan)
    counts = np.zeros(n-1, dtype=np.int64)
    for frame in range(max(0, low-extension), min(n-2, high+extension)+1):
        if progress:
            progress(50+int(50*(frame-max(0,low-extension))/max(1,min(n-2,high+extension)-max(0,low-extension)+1)))
        offset = frame-int(np.clip(frame, low, high))
        # 未标定的外侧偏移不外推，保留名义步进。
        if abs(offset) > radius:
            continue
        try:
            estimate = pair(frame, frame)
        except GfdaUnsupportedMotion as error:
            raise GfdaError(f"第 {frame+1}–{frame+2} 帧运动超出范围：{error.reason}") from error
        except GfdaError as error:
            if low <= frame <= high:
                try:
                    estimate = recover_phase(frame,low,high,nominal_phase,calibration,pair)
                except GfdaError as group_error:
                    raise GfdaError(f"第 {frame+1}–{frame+2} 帧无法估计：{group_error.reason}") from error
            else:
                continue
        offset = frame-int(np.clip(frame, low, high))
        factor = calibration.coefficients[offset+radius] if offset else 1.
        corrected = estimate.phase_rad*factor
        if not -np.pi < corrected < 2*np.pi or corrected == 0:
            raise GfdaError(f"第 {frame+1} 帧边界补偿后步进超出可靠范围。")
        phase[frame], confidence[frame] = corrected, estimate.confidence
        counts[frame], residual[frame] = estimate.pixel_count, estimate.relative_residual
    # 核心每对已逐一强制通过；外侧只能延伸到第一个不可观测帧对。
    # 弱包络尾部的零散拟合不能跨缺口加入核心，丢弃这些观测后由调用方检查3%能量。
    first,last = low,high
    while first > 0 and confidence[first-1] > 0:
        first -= 1
    while last < n-2 and confidence[last+1] > 0:
        last += 1
    retained = (np.arange(n-1) >= first)&(np.arange(n-1) <= last)
    phase[~retained],confidence[~retained],counts[~retained],residual[~retained] = nominal_phase,0.,0,np.nan
    raw = start_um+np.r_[0., np.cumsum(phase/(2*carrier))]
    positions = raw.copy()
    if smooth_positions:
        # 平滑位置而不是强度或高度；端点保留，以维持起点和总行程。
        positions[1:-1] = .25*raw[:-2]+.5*raw[1:-1]+.25*raw[2:]
    if not np.isfinite(positions).all():
        raise GfdaError("恢复坐标含非法数值，无法执行 GFDA。")
    return ScanEstimate(raw, positions, phase, confidence, counts, residual, (low, high), calibration)
