"""公共载频、全场相位偏差参考与逐像素级次校正，不执行空间后处理。"""

from typing import TypedDict

import numpy as np

from app.reconstruction.spectrum import FloatArray, SpectrumResult


class _High1GDiagnostics(TypedDict):
    phi0: FloatArray
    phi0_map: FloatArray
    phase_height_before_order_nm: FloatArray
    fringe_order_map: FloatArray
    height_period_nm: float
    high1g_phase_reference_rad: float
    high1g_phase_reference_concentration: float
    high1g_reference_offset_nm: float
    postprocessing: str
    implementation_scope: str


def _phase_bias_reference(front: SpectrumResult) -> tuple[float, float]:
    """以单材料的圆均值估计相干/相位偏差，保留整周期以外的原始相位。"""
    # 拟合截距携带相位位置与相干位置的差，其分支可能相差整数个 2π。
    # 普通均值会受展开分支影响，圆均值只估计共同的周期内偏差。
    phasor = np.mean(np.exp(1j * front.intercept[front.valid]))
    concentration = float(abs(phasor))
    if not np.isfinite(phasor) or concentration <= np.finfo(float).eps:
        raise ArithmeticError("High1G全场相位偏差参考不可确定。")
    return float(np.angle(phasor)), concentration


def reconstruct_high1g(front: SpectrumResult, common_k0: float | None = None) -> tuple[FloatArray, _High1GDiagnostics]:
    """光学波数K对应强度相位2Kz；前端坐标误差须在频谱计算前解决。"""
    valid = front.valid
    k = (float(front.peak_bin[valid].mean()) * np.pi / (front.frame_count * front.step_um)
         if common_k0 is None else float(common_k0))
    if not np.isfinite(k) or k <= 0:
        raise ValueError("High1G需要有限正公共K0。")
    center_bin = k * front.frame_count * front.step_um / np.pi
    phase = front.intercept + front.slope * center_bin
    phase_height = front.reference_um + phase / (2 * k)
    period = np.pi / k
    reference_phase, concentration = _phase_bias_reference(front)
    reference_offset = reference_phase / (2 * k)
    # 相干位置与相位位置可有共同的非零偏差；围绕该参考选整数周期，
    # 避免把偏差接近半周期的正常像素按噪声分成两个级次。
    # 参考只参与选级次，不从细高度扣除，也不修改空间纹理或真实台阶。
    delta = phase_height - front.coarse_um - reference_offset
    # 先减去过大的正级次，再补偿负级次；相对参考恰好±半周期时保持原值。
    turns = np.where(delta > period / 2, np.ceil((delta - period / 2) / period),
                     np.where(delta < -period / 2, np.floor((delta + period / 2) / period), 0))
    height = np.where(valid, phase_height - turns * period, np.nan)
    return height, {
        'phi0': np.where(valid, phase, np.nan),
        'phi0_map': np.where(valid, phase, np.nan),
        'phase_height_before_order_nm': np.where(valid, phase_height * 1000, np.nan),
        'fringe_order_map': np.where(valid, -turns, np.nan),
        'height_period_nm': period * 1000,
        'high1g_phase_reference_rad': reference_phase,
        'high1g_phase_reference_concentration': concentration,
        'high1g_reference_offset_nm': reference_offset * 1000,
        'postprocessing': 'none',
        'implementation_scope': '公共K0相位细化与单材料全场相位偏差参考的级次校正；实际N帧频谱前端，无空间连接或滤波',
    }
