"""GFDA 空间相位拟合：七参数包络模型和 13 点 PSI 向量。"""
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from app.reconstruction.gfda_envelope import direction_from_moments

FloatArray = NDArray[np.float64]
MIN_PIXELS: Final = 16
MAX_CONDITION: Final = 1.e6
MAX_RELATIVE_RESIDUAL: Final = .45
MIN_CONTRAST: Final = .005
PHASE_MARGIN: Final = .01
CONFIDENCE_PIXEL_TARGET: Final = 64
MIN_ENVELOPE_VARIATION: Final = .02


class GfdaError(ValueError):
    """数据不满足 GFDA 可观测性或标定约束，禁止静默转普通 FDA。"""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"GFDA：{reason}")


class GfdaUnsupportedMotion(GfdaError):
    """有方向证据但超出本版支持范围，不允许换参考组掩盖该证据。"""


@dataclass(frozen=True, slots=True)
class PairEstimate:
    phase_rad: float
    pixel_count: int
    condition: float
    relative_residual: float
    confidence: float


def model_basis(q: FloatArray) -> FloatArray:
    """q 的单位为 rad；正弦负号与原厂七系数模型一致。"""
    cosine, sine = np.cos(q), np.sin(q)
    return np.column_stack((np.ones_like(q), q*q*cosine, q*cosine, cosine,
                            -q*q*sine, -q*sine, -sine))


# m=-6..6，q=m*pi/4；消去直流与一次包络项，不随采样帧数缩放。
PSI_WEIGHTS: Final = np.array([
    [0, -4, -12, -12, 0, 16, 24, 16, 0, -12, -12, -4, 0],
    [-3, -4, 0, 12, 21, 16, 0, -16, -21, -12, 0, 4, 3],
], dtype=float)
PSI_OPERATOR: Final = PSI_WEIGHTS @ model_basis(np.arange(-6, 7)*np.pi/4)


def estimate_pair(heights_um: FloatArray, dc: FloatArray, first: FloatArray,
                  second: FloatArray, group_um: float, carrier: float,
                  phase_half_width: float = np.pi, *,
                  phase_reference_um: FloatArray | None = None,
                  expected_phase: float | None = None,
                  allow_reverse: bool = False,
                  use_centroid: bool = True) -> PairEstimate:
    """同一参考组拟合两帧；短倒退仅在显式允许且包络方向一致时返回负值。"""
    offset = (heights_um-group_um)*2*carrier
    selected = (np.isfinite(offset) & (np.abs(offset) <= phase_half_width)
                & np.isfinite(dc) & (dc > 0) & np.isfinite(first) & np.isfinite(second))
    count = int(selected.sum())
    if count < MIN_PIXELS:
        raise GfdaError(f"参考像素不足（{count}，至少 {MIN_PIXELS}）。")
    q = (offset[selected] if phase_reference_um is None
         else (phase_reference_um[selected]-group_um)*2*carrier)
    q = q-(q.min()+q.max())/2
    design = model_basis(q)
    # 各像素反射率造成的直流差异先归一化；共同幅值不影响向量夹角。
    signals = np.column_stack((first[selected], second[selected]))/dc[selected, None]-1
    contrast = np.std(signals, axis=0)
    if np.min(contrast) < MIN_CONTRAST:
        raise GfdaError("参考条纹调制度不足。")
    coefficients, _, rank, singular = np.linalg.lstsq(design, signals, rcond=None)
    condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else np.inf
    if rank < design.shape[1] or condition > MAX_CONDITION:
        raise GfdaError("参考像素相位覆盖不足，七参数拟合秩亏或病态。")
    residual = float(np.max(np.sqrt(np.mean((design@coefficients-signals)**2, axis=0))/contrast))
    if residual > MAX_RELATIVE_RESIDUAL:
        raise GfdaError("参考像素不符合共同轴向运动模型，拟合残差过大。")
    vectors = PSI_OPERATOR@coefficients
    norms = np.linalg.norm(vectors, axis=0)
    if not np.isfinite(norms).all() or np.min(norms) < MIN_CONTRAST:
        raise GfdaError("拟合相位向量退化。")
    dot = float(vectors[:, 0]@vectors[:, 1])
    cross = float(vectors[0, 0]*vectors[1, 1]-vectors[1, 0]*vectors[0, 1])
    phase = float(np.arccos(np.clip(dot/np.prod(norms), -1., 1.)))
    if expected_phase is not None:
        signed = float(np.arctan2(-cross,dot))
        phase = signed+2*np.pi*round((expected_phase-signed)/(2*np.pi))
        # 包络可观测时，即使主值看似正向也检查方向，避免大幅倒退折回正半周期。
        grid = np.linspace(q.min(),q.max(),257)
        envelope_basis = np.column_stack((grid**2,grid,np.ones_like(grid)))
        cosine = envelope_basis@coefficients[1:4]
        sine = envelope_basis@coefficients[4:7]
        amplitude = cosine**2+sine**2
        peaks = np.argmax(amplitude,axis=0)
        variation = np.ptp(amplitude,axis=0)/np.max(amplitude,axis=0)
        prominence = (np.max(amplitude,axis=0)-np.maximum(amplitude[0],amplitude[-1]))/np.max(amplitude,axis=0)
        # 近平坦包络的浮点噪声也可能制造内部“峰”；2%是方向可观测性的工程门禁。
        # 峰必须在观测两侧都有支撑；靠边的二次拟合极值不能推翻可靠主值方向。
        interior = (not np.any((peaks == 0)|(peaks == len(grid)-1))
                    and np.min(variation) > MIN_ENVELOPE_VARIATION
                    and np.min(prominence) > MIN_ENVELOPE_VARIATION)
        envelope_motion = float(grid[peaks[1]]-grid[peaks[0]])
        # 包络位移的网格量化误差为至多两个评价间隔；不是对表面作滤波或扣图。
        direction_tolerance = max(abs(signed)/2,2*(grid[1]-grid[0]))
        resolved_reverse = (allow_reverse and -np.pi+PHASE_MARGIN < signed < -PHASE_MARGIN
                            and interior and envelope_motion < 0
                            and abs(envelope_motion-signed) <= direction_tolerance)
        if use_centroid and signed < -PHASE_MARGIN:
            direction = direction_from_moments(q,signals,design,coefficients,
                                              MIN_ENVELOPE_VARIATION,MAX_CONDITION)
            if direction > 0:
                phase = signed+2*np.pi
            elif direction < 0 and allow_reverse:
                phase = signed
            else:
                raise GfdaError('包络方向在不同谐波模型中不可观测或不一致，无法确定相位分支。')
        elif resolved_reverse:
            phase = signed
        elif not PHASE_MARGIN < phase < 2*np.pi-PHASE_MARGIN:
            raise GfdaError('扫描步进方向无法判定或存在整周期歧义。')
        alternative = signed-2*np.pi
        counter_evidence = (signed > PHASE_MARGIN and interior and envelope_motion < 0
                            and abs(envelope_motion-alternative) <= abs(alternative)/2)
        if counter_evidence:
            direction = (direction_from_moments(q,signals,design,coefficients,
                                                MIN_ENVELOPE_VARIATION,MAX_CONDITION)
                         if use_centroid else -1)
            if direction < 0:
                raise GfdaUnsupportedMotion('白光包络确认跨半周期反向移动，超出本版倒退支持范围。')
        if not use_centroid and phase > 0 and cross >= 0 and (not interior or envelope_motion <= 0
                           or abs(envelope_motion-phase) > phase/2):
            raise GfdaError('相位分支与白光包络方向不一致，无法区分倒退和跨半周期。')
    else:
        # 保留局部原厂对照的acos正常路径；默认调用仍明确拒绝倒退与半周期歧义。
        if cross >= 0 or not PHASE_MARGIN < phase < np.pi-PHASE_MARGIN:
            raise GfdaError("扫描步进反向、接近零或存在半周期歧义。")
    # 高度递增坐标中，正向扫描使空间相位递减；保留 acos 幅值并检查方向。
    # 这是拟合质量分数，不是测量误差的统计置信概率，也不是 64 帧要求。
    confidence = float((1-residual)*min(1., count/CONFIDENCE_PIXEL_TARGET))
    return PairEstimate(phase, count, condition, residual, confidence)
