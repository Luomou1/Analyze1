"""Core FDA 全扫描前端：ProcessPixel 0xE0E50 / fitter 0xE0B40。"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.spectrum import FloatArray, SpectrumResult
from app.reconstruction.fda_config import FdaConfig
from app.reconstruction.fda_input import prepare_samples


@dataclass(frozen=True, slots=True)
class FdaSpectrum(SpectrumResult):
    peak_frame: NDArray[np.int64]
    phase_origin_um: FloatArray


@dataclass(frozen=True, slots=True)
class FdaFit:
    slope: FloatArray
    intercept: FloatArray
    peak_bin: FloatArray
    valid: NDArray[np.bool_]
    left: NDArray[np.int64]
    right: NDArray[np.int64]
    phase: FloatArray
    power: FloatArray


def centered_phase(spectra: NDArray[np.complex128], bins: NDArray[np.int64]) -> FloatArray:
    """保持Core奇数bin分别翻转实/虚部，以及实轴上的负零约定。"""
    sign = (-1.)**bins
    imaginary = spectra.imag.copy()
    # 不同FFT内核在精确实轴上可能返回-0或舍入残差。仅归一化double舍入量级，
    # 避免±π分支差传播到原厂的单次±2π展开；不能用复数乘1丢掉负零。
    axis = (imaginary != 0.) & (np.abs(imaginary) <= 8*np.finfo(float).eps*np.abs(spectra.real))
    imaginary[axis] = -0.
    return np.arctan2(imaginary*sign, spectra.real*sign)


def fit_spectrum(spectra: NDArray[np.complex128], bins: NDArray[np.int64],
                 threshold: float, fft_length: int) -> FdaFit:
    """从功率主峰双向展开连续有效带，以绝对 bin 做 double 加权拟合。"""
    power = spectra.real**2+spectra.imag**2
    phase = centered_phase(spectra, bins)
    good = np.isfinite(power) & (power > threshold)
    rows = np.arange(len(spectra))
    peak = np.argmax(np.where(good, power, 0.), axis=1)
    left = peak.copy(); right = peak.copy()
    peak_valid = good[rows, peak]
    expanded = np.full_like(phase, np.nan)
    expanded[rows[peak_valid], peak[peak_valid]] = phase[rows[peak_valid], peak[peak_valid]]
    for direction, edge in ((-1, left), (1, right)):
        alive = peak_valid.copy()
        for distance in range(1, len(bins)):
            cols = peak + direction*distance
            alive &= (cols >= 0) & (cols < len(bins))
            rr = rows[alive]
            alive[rr[~good[rr, cols[rr]]]] = False
            rr = rows[alive]; cc = cols[alive]
            delta = phase[rr, cc] - expanded[rr, cc-direction]
            # 原厂每一相邻点只校正一次 ±2π，不换成通用 unwrap。
            expanded[rr, cc] = phase[rr, cc] + np.where(delta > np.pi, -2*np.pi,
                                                    np.where(delta < -np.pi, 2*np.pi, 0.))
            edge[rr] = cc
    valid = peak_valid & (right-left >= 2) & (peak > left) & (peak < right)
    weights = np.where(np.isfinite(expanded), power, 0.)
    values = np.nan_to_num(expanded, nan=0.)
    sums = np.zeros((5, len(rows)))
    # 保留原厂沿 bin 顺序累加，避免窄频带的大数相减放大求和差异。
    for j, k in enumerate(bins):
        w = weights[:, j]; wy = w*values[:, j]
        sums += np.stack((w, w*k, w*k*k, wy, wy*k))
    s0, s1, s2, t0, t1 = sums
    determinant = s0*s2-s1*s1
    valid &= determinant > 0
    slope = np.full(len(rows), np.nan); intercept = slope.copy(); frequency = slope.copy()
    np.divide(s0*t1-s1*t0, determinant, out=slope, where=valid)
    np.divide(s2*t0-s1*t1, determinant, out=intercept, where=valid)
    # 原厂拟合器在区间触及 N/2 时返回零系数，但仍计入主峰统计。
    boundary = valid & (bins[right]+1 >= fft_length//2)
    slope[boundary] = 0.; intercept[boundary] = 0.
    rr = rows[valid]; cc = peak[valid]
    denominator = 2*(power[rr, cc-1]+power[rr, cc+1]-2*power[rr, cc])
    frequency[rr] = bins[cc] + (power[rr, cc-1]-power[rr, cc+1])/denominator
    return FdaFit(slope, intercept, frequency, valid, bins[left], bins[right], expanded, power)


def fda_bins(count: int, frequency_mode: int = 0) -> NDArray[np.int64]:
    """全扫描默认频带；64 点采用 Core 默认 13～21 分支。"""
    return np.arange(13, 22, dtype=np.int64) if count == 64 and frequency_mode == 0 else np.arange(2, count//2, dtype=np.int64)


def reconstruct_fda_spectrum(cube: NDArray[np.floating], step_um: float,
                             start_um: float = 0., maximum: float = 4095.,
                             progress: Callable[[int], None] | None = None, *,
                             config: FdaConfig = FdaConfig(), peak_frames: FloatArray | None = None,
                             input_valid: NDArray[np.bool_] | None = None) -> FdaSpectrum:
    """按原厂峰帧/窗口坐标提取输入，FFT仍使用NumPy，频点门限独立配置。"""
    if cube.ndim != 3 or cube.shape[-1] < 10 or not np.isfinite(step_um) or step_um == 0:
        raise ValueError("普通FDA需要至少10帧和非零扫描步长。")
    if not np.isfinite(maximum) or maximum <= 0 or not np.isfinite(start_um):
        raise ValueError("普通FDA强度或扫描参数无效。")
    shape = cube.shape[:2]; saved = cube.shape[-1]; flat = cube.reshape(-1, saved)
    if (peak_frames is not None and peak_frames.shape != shape) or (input_valid is not None and input_valid.shape != shape):
        raise ValueError('FDA峰帧图或有效范围与图像尺寸不一致。')
    if input_valid is not None and input_valid.dtype != np.bool_:
        raise ValueError('FDA输入有效范围必须为布尔矩阵。')
    required = np.ones(shape, dtype=bool) if input_valid is None else input_valid
    if not np.all(np.isfinite(cube).all(axis=-1) | ~required):
        raise ValueError('FDA有效像素的扫描强度必须有限。')
    count = saved if config.window_length is None else config.window_length
    bins = fda_bins(count, config.frequency_mode); threshold = 16*(config.minimum_modulation*maximum/100)**2
    base_frames = np.zeros(len(flat), dtype=np.int64); peak_map = base_frames.copy()
    slope, intercept, peaks, powers = (np.full(len(flat), np.nan) for _ in range(4))
    valid = np.zeros(len(flat), dtype=bool)
    left = np.zeros(len(flat), dtype=np.int64); right = left.copy()
    for start in range(0, len(flat), 2048):
        end = min(start+2048, len(flat)); block = flat[start:end].astype(float)
        prepared = prepare_samples(block, step_um, config,
            None if peak_frames is None else peak_frames.ravel()[start:end],
            None if input_valid is None else input_valid.ravel()[start:end])
        spectrum = np.conj(np.fft.rfft(prepared.signals, axis=1))[:, bins]
        fitted = fit_spectrum(spectrum, bins, threshold, count)
        # Core定位仅执行频谱功率/窗口判断，不附加原始灰度饱和掩膜。
        ok = fitted.valid & prepared.valid
        base_frames[start:end] = prepared.base_frames; peak_map[start:end] = prepared.peak_frames
        slope[start:end] = np.where(ok, fitted.slope, np.nan)
        intercept[start:end] = np.where(ok, fitted.intercept, np.nan)
        peaks[start:end] = np.where(ok, fitted.peak_bin, np.nan)
        powers[start:end] = np.where(ok, fitted.power.max(axis=1), np.nan)
        valid[start:end] = ok; left[start:end] = fitted.left; right[start:end] = fitted.right
        if progress:
            progress(int(70*end/len(flat)))
    step_um = abs(step_um)
    reference = start_um+base_frames.reshape(shape)*step_um
    phase_origin = start_um+peak_map.reshape(shape)*step_um
    coarse = reference+slope.reshape(shape)*count*step_um/(2*np.pi)
    phase = intercept+slope*peaks
    return FdaSpectrum(coarse, phase.reshape(shape), slope.reshape(shape), intercept.reshape(shape),
                          peaks.reshape(shape), powers.reshape(shape), valid.reshape(shape),
                          left.reshape(shape), right.reshape(shape), reference, count, step_um,
                          peak_map.reshape(shape), phase_origin)
