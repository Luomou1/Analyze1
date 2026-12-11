"""High2G-64：完整扫描固定两帧差分，连续原始64帧与严格功率带。"""
from collections.abc import Callable
from dataclasses import dataclass
from enum import IntFlag
from typing import Final, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray
from app.reconstruction.spectrum import FloatArray, SpectrumResult, phase_fit

FFT_LENGTH: Final = 64
PEAK_BEFORE: Final = 32
BLOCK_PIXELS: Final = 512
MINIMUM_MODULATION_PERCENT: Final = 7
DIFFERENCE_LAG: Final = 2
NATIVE_THRESHOLD_KAPPA: Final = 6_872_000_102_400.
NATIVE_FFT_GAIN: Final = 262_144.
NATIVE_WORD_POWER_FACTOR: Final = 256.

High2G64Fit: TypeAlias = tuple[
    FloatArray, FloatArray, FloatArray, NDArray[np.bool_], NDArray[np.int64],
    NDArray[np.int64], FloatArray | NDArray[np.float32], NDArray[np.float32], NDArray[np.complex128],
]


class High2G64Error(ValueError):
    """High2G-64 输入或可观测窗口不满足分析条件。"""


class PeakStatus(IntFlag):
    VALID = 0
    WINDOW_INCOMPLETE = 1
    NO_POSITIVE_DIFFERENCE = 2
    SATURATED = 4
    NO_POWER_PEAK = 8
    INSUFFICIENT_POWER_BAND = 16
    FIT_FAILED = 32


@dataclass(frozen=True, slots=True)
class High2G64Samples:
    signals: FloatArray
    peak_frames: NDArray[np.int64]
    sample_frames: NDArray[np.int64]
    valid: NDArray[np.bool_]
    status: NDArray[np.uint8]
    difference_max: FloatArray


class High2G64Details(TypedDict):
    high2g64_peak_frame_map: NDArray[np.int64]
    high2g64_window_start_map: NDArray[np.int64]
    high2g64_window_end_map: NDArray[np.int64]
    high2g64_difference_max_map: FloatArray
    high2g64_peak_status_map: NDArray[np.uint8]
    high2g64_input_valid_mask: NDArray[np.bool_]
    high2g64_total_frames: int
    high2g64_power_threshold: float
    high2g64_band_policy: str
    high2g64_auto_band: bool


def high2g64_power_threshold(maximum: float) -> float:
    """原厂常量换到未放大的DFT功率；项目8位/还原Mono12对应两种工作器。"""
    # Mono12文件的左移4位已在读取层撤销；FFT使用0..4095，配套原厂
    # 16位工作器的256倍功率尺度。不能再按TIFF的左对齐存储放大样本。
    factor = 1. if maximum <= 255 else NATIVE_WORD_POWER_FACTOR
    return MINIMUM_MODULATION_PERCENT**2*NATIVE_THRESHOLD_KAPPA/NATIVE_FFT_GAIN**2*factor


def prepare_high2g_64_signals(cube: FloatArray, maximum: float) -> High2G64Samples:
    """固定I[f]-I[f-2]原始有符号差分；窗口不足无效，不跨接扫描首尾。"""
    data = np.asarray(cube, dtype=float)
    if data.ndim < 2 or data.shape[-1] < FFT_LENGTH or not data.size:
        raise High2G64Error('High2G-64 需要至少64帧真实扫描样本。')
    if not np.isfinite(data).all() or not np.isfinite(maximum) or maximum <= 0:
        raise High2G64Error('High2G-64 强度或饱和上限无效。')
    block = data.reshape(-1, data.shape[-1])
    n = block.shape[1]
    # 浮点转换在相减之前完成，避免uint16下降差分下溢。argmax保留
    # 最早并列最大值；非正最大值保持原厂p=0、Cmax=0的未定位语义。
    difference = block[:, DIFFERENCE_LAG:]-block[:, :-DIFFERENCE_LAG]
    candidates = np.argmax(difference, axis=1)
    difference_max = np.maximum(difference[np.arange(len(block)), candidates], 0.)
    positive = difference_max > 0
    peaks = np.where(positive, candidates+DIFFERENCE_LAG, 0).astype(np.int64)
    complete = (peaks >= PEAK_BEFORE) & (peaks <= n-PEAK_BEFORE)
    status = np.zeros(len(block), dtype=np.uint8)
    status[~positive] |= np.uint8(PeakStatus.NO_POSITIVE_DIFFERENCE)
    status[positive & ~complete] |= np.uint8(PeakStatus.WINDOW_INCOMPLETE)
    status[np.any(block >= maximum, axis=1)] |= np.uint8(PeakStatus.SATURATED)
    valid = status == PeakStatus.VALID
    frames = np.full((len(block), FFT_LENGTH), -1, dtype=np.int64)
    signals = np.zeros((len(block), FFT_LENGTH), dtype=float)
    frames[valid] = peaks[valid, None]-PEAK_BEFORE+np.arange(FFT_LENGTH)[None, :]
    signals[valid] = np.take_along_axis(block[valid], frames[valid], axis=1)
    return High2G64Samples(signals, peaks, frames, valid, status, difference_max)


def fit_high2g_64_samples(samples: High2G64Samples, maximum: float,
                         unwrap_method: str, window_size: int,
                         automatic_power_band: bool = True) -> High2G64Fit:
    """自动模式严格连续过门限；手动模式沿用Normal的非零邻点及左右点数。"""
    bins = np.arange(2, FFT_LENGTH//2, dtype=np.int64)
    spectra = np.conj(np.fft.rfft(samples.signals, axis=1))
    fitted = phase_fit(spectra[:, bins], bins, high2g64_power_threshold(maximum),
                       unwrap_method, None if automatic_power_band else window_size,
                       strict_power_band=automatic_power_band)
    slope, intercept, peaks, valid, left, right, expanded, power = fitted
    if unwrap_method == 'unwrap1':
        slope = slope+np.pi
    valid &= samples.valid
    slope[~valid] = np.nan
    intercept[~valid] = np.nan
    peaks[~valid] = np.nan
    return slope, intercept, peaks, valid, left, right, expanded, power, spectra


def high2g64_fit_status(samples: High2G64Samples, maximum: float, valid: NDArray[np.bool_],
                      left: NDArray[np.int64], right: NDArray[np.int64],
                      power: FloatArray | NDArray[np.float32]) -> NDArray[np.uint8]:
    """正式输出和像素诊断共用逐级无效原因，避免只显示笼统的拟合失败。"""
    status = samples.status.copy()
    powered = np.any(power > high2g64_power_threshold(maximum), axis=1)
    short_band = powered & (right-left < 2)
    status[samples.valid & ~powered] |= np.uint8(PeakStatus.NO_POWER_PEAK)
    status[samples.valid & short_band] |= np.uint8(PeakStatus.INSUFFICIENT_POWER_BAND)
    status[samples.valid & powered & ~short_band & ~valid] |= np.uint8(PeakStatus.FIT_FAILED)
    return status


def reconstruct_high2g_64_spectrum(cube: FloatArray, step_um: float, start_um: float = 0.,
                                  maximum: float = 4095., unwrap_method: str = 'exe',
                                  window_size: int = 3,
                                  progress: Callable[[int], None] | None = None,
                                  automatic_power_band: bool = True,
                                  ) -> tuple[SpectrumResult, High2G64Details]:
    """按块差分定位/拟合，保存原始扫描坐标、判别量及无效原因。"""
    if cube.ndim != 3 or cube.shape[-1] < FFT_LENGTH or not cube.size:
        raise High2G64Error('High2G-64 需要三维数据和至少64帧真实扫描样本。')
    if not np.isfinite([step_um, start_um]).all() or step_um <= 0:
        raise High2G64Error('High2G-64 需要有限起点和正扫描步长。')
    shape = cube.shape[:2]
    flat = cube.reshape(-1, cube.shape[-1])
    slope, intercept, peaks, powers = (np.full(len(flat), np.nan) for _ in range(4))
    references = np.zeros(len(flat))
    valid = np.zeros(len(flat), dtype=bool)
    left = np.zeros(len(flat), dtype=np.int64)
    right = left.copy()
    difference_peaks = left.copy()
    starts = np.full(len(flat), -1, dtype=np.int64)
    ends = starts.copy()
    differences = np.zeros(len(flat))
    statuses = np.zeros(len(flat), dtype=np.uint8)
    input_valid = valid.copy()
    for begin in range(0, len(flat), BLOCK_PIXELS):
        end = min(len(flat), begin+BLOCK_PIXELS)
        prepared = prepare_high2g_64_signals(flat[begin:end], maximum)
        b, a, p, ok, l, r, _, w, _ = fit_high2g_64_samples(
            prepared, maximum, unwrap_method, window_size, automatic_power_band)
        slope[begin:end], intercept[begin:end], peaks[begin:end] = b, a, p
        powers[begin:end] = np.where(ok, w.max(axis=1), np.nan)
        valid[begin:end], left[begin:end], right[begin:end] = ok, l, r
        # 64点奇数bin翻转把相位参考移到下标32，恰好是原始差分峰。
        references[begin:end] = start_um+prepared.peak_frames*step_um
        difference_peaks[begin:end] = np.where(prepared.difference_max > 0, prepared.peak_frames+1, 0)
        starts[begin:end] = np.where(prepared.valid, prepared.sample_frames[:, 0]+1, -1)
        ends[begin:end] = np.where(prepared.valid, prepared.sample_frames[:, -1]+1, -1)
        differences[begin:end] = prepared.difference_max
        statuses[begin:end] = high2g64_fit_status(prepared, maximum, ok, l, r, w)
        input_valid[begin:end] = prepared.valid
        if progress:
            progress(int(70*end/len(flat)))
    coarse = references+slope*FFT_LENGTH*step_um/(2*np.pi)
    phase = intercept+slope*peaks
    arrays = [a.reshape(shape) for a in (coarse, phase, slope, intercept, peaks, powers, valid, left, right)]
    front = SpectrumResult(*arrays, references.reshape(shape), FFT_LENGTH, step_um)
    details: High2G64Details = {
        'high2g64_peak_frame_map': difference_peaks.reshape(shape),
        'high2g64_window_start_map': starts.reshape(shape),
        'high2g64_window_end_map': ends.reshape(shape),
        'high2g64_difference_max_map': differences.reshape(shape),
        'high2g64_peak_status_map': statuses.reshape(shape),
        'high2g64_input_valid_mask': input_valid.reshape(shape),
        'high2g64_total_frames': cube.shape[-1],
        'high2g64_power_threshold': high2g64_power_threshold(maximum),
        'high2g64_band_policy': 'automatic_threshold_contiguous' if automatic_power_band else 'fixed_frequency_window',
        'high2g64_auto_band': automatic_power_band,
    }
    return front, details
