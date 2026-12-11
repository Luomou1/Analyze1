"""high2g-new：Metro的完整扫描差分、连续窗口、窄频带和最多8点拟合。"""
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.high2g_64 import PeakStatus
from app.reconstruction.high2g_new_config import High2GNewConfig, WindowPolicy, WINDOW_SPAN_UM
from app.reconstruction.high2g_new_fit import fit_metro_phase
from app.reconstruction.spectrum import FloatArray, SpectrumResult

BLOCK_PIXELS: Final = 2048
DIFFERENCE_LAG: Final = 2
High2GNewFit: TypeAlias = tuple[
    FloatArray, FloatArray, FloatArray, NDArray[np.bool_], NDArray[np.int64],
    NDArray[np.int64], FloatArray | NDArray[np.float32], NDArray[np.float32], NDArray[np.complex128],
]


class High2GNewError(ValueError):
    """high2g-new输入或频谱不满足条件。"""


@dataclass(frozen=True, slots=True)
class High2GNewSamples:
    signals: FloatArray
    peak_frames: NDArray[np.int64]
    sample_frames: NDArray[np.int64]
    valid: NDArray[np.bool_]
    status: NDArray[np.uint8]
    difference_max: FloatArray


class High2GNewDetails(TypedDict):
    high2g_new_peak_frame_map: NDArray[np.int64]
    high2g_new_window_start_map: NDArray[np.int64]
    high2g_new_window_end_map: NDArray[np.int64]
    high2g_new_difference_max_map: FloatArray
    high2g_new_peak_status_map: NDArray[np.uint8]
    high2g_new_input_valid_mask: NDArray[np.bool_]
    high2g_new_total_frames: int
    high2g_new_effective_frames: int
    high2g_new_window_span_um: float
    high2g_new_peak_search_scope: str
    high2g_new_power_threshold: float
    high2g_new_band_policy: str
    high2g_new_input_policy: str
    high2g_new_search_bins: NDArray[np.int64]
    high2g_new_fit_point_count_map: NDArray[np.int64]
    high2g_new_fit_band_end_map: NDArray[np.int64]
    high2g_new_difference_quantum: float


def high2g_new_power_threshold(maximum: float, config: High2GNewConfig | None = None) -> float:
    """与Metro相同的float32常量、调制度和输入倍率换算。"""
    return (config or High2GNewConfig()).power_threshold(maximum)


def high2g_new_window_length(step_um: float) -> int:
    """Metro按4.56/步长向上取整数，允许奇数长度。"""
    return High2GNewConfig().window_length(step_um, 0)


def prepare_high2g_new_signals(block: FloatArray, maximum: float, step_um: float,
                              config: High2GNewConfig | None = None) -> High2GNewSamples:
    """完整扫描定位，按Metro窗口组织样本；只检查FFT输入窗口饱和。"""
    config = config or High2GNewConfig()
    data = np.asarray(block, dtype=float)
    if data.ndim < 2 or not data.size or data.shape[-1] < 10:
        raise High2GNewError('high2g-new需要至少10帧真实扫描样本矩阵。')
    n = config.window_length(step_um, data.shape[-1])
    if data.shape[-1] < n:
        raise High2GNewError(f'high2g-new需要至少{n}帧真实扫描样本。')
    if not np.isfinite(data).all() or not np.isfinite(maximum) or maximum <= 0:
        raise High2GNewError('high2g-new强度或饱和上限无效。')
    data = data.reshape(-1, data.shape[-1])
    m, half = data.shape[-1], n//2
    difference = data[:, DIFFERENCE_LAG:]-data[:, :-DIFFERENCE_LAG]
    if config.quantize_peak:
        quantum = (8 if maximum <= 255 else 32)/config.native_gain
        difference = np.floor(difference/quantum)*quantum
    candidates = np.argmax(difference, axis=1)
    cmax = np.maximum(difference[np.arange(len(data)), candidates], 0.)
    # 保存当前帧f；argmax保留最早并列最大值，默认不量化。
    peaks = np.where(cmax > 0, candidates+DIFFERENCE_LAG, 0).astype(np.int64)
    status = np.zeros(len(data), dtype=np.uint8)
    status[cmax <= 0] |= np.uint8(PeakStatus.NO_POSITIVE_DIFFERENCE)
    starts = peaks-half
    if config.window_policy is WindowPolicy.FULL:
        starts = np.zeros(len(data), dtype=np.int64)
    complete = (cmax > 0) & (starts >= 0) & (starts+n <= m)
    status[(cmax > 0) & ~complete] |= np.uint8(PeakStatus.WINDOW_INCOMPLETE)
    # 完整窗口即使饱和也保留原始样本供频谱诊断；最终有效性仍由状态控制。
    indices = np.full((len(data), n), -1, dtype=np.int64)
    signals = np.zeros((len(data), n), dtype=float)
    if config.window_policy is WindowPolicy.FULL:
        # Metro完整扫描模式即使未定位也保留全记录，饱和判定和诊断仍以真实数据为准。
        indices[:] = np.arange(n)[None, :]
        signals[:] = data
    else:
        indices[complete] = starts[complete, None]+np.arange(n)[None, :]
        signals[complete] = np.take_along_axis(data[complete], indices[complete], axis=1)
    status[np.any(signals >= maximum, axis=1)] |= np.uint8(PeakStatus.SATURATED)
    return High2GNewSamples(signals, peaks, indices, status == 0, status, cmax)


def fit_high2g_new_samples(samples: High2GNewSamples, maximum: float,
                          unwrap_method: str, config: High2GNewConfig | None = None) -> High2GNewFit:
    """Metro固定左向右展开；旧unwrap参数仅保留调用兼容。"""
    config = config or High2GNewConfig()
    n = samples.signals.shape[-1]
    bins = config.search_bins(n)
    spectra = np.conj(np.fft.rfft(samples.signals, axis=1))
    slope, intercept, peaks, valid, left, right, expanded, power = fit_metro_phase(
        spectra[:, bins], bins, high2g_new_power_threshold(maximum, config), n)
    valid &= samples.valid
    slope[~valid] = intercept[~valid] = peaks[~valid] = np.nan
    return slope, intercept, peaks, valid, left, right, expanded, power, spectra


def high2g_new_fit_status(samples: High2GNewSamples, maximum: float,
                        valid: NDArray[np.bool_], left: NDArray[np.int64],
                        right: NDArray[np.int64], power: NDArray[np.float32],
                        config: High2GNewConfig | None = None) -> NDArray[np.uint8]:
    """保留连续窗口不足、差分、饱和与频谱阶段的无效原因。"""
    status = samples.status.copy()
    powered = np.any(power > np.float32(high2g_new_power_threshold(maximum, config)), axis=1)
    short = powered & (right-left < 2)
    status[samples.valid & ~powered] |= np.uint8(PeakStatus.NO_POWER_PEAK)
    status[samples.valid & short] |= np.uint8(PeakStatus.INSUFFICIENT_POWER_BAND)
    status[samples.valid & powered & ~short & ~valid] |= np.uint8(PeakStatus.FIT_FAILED)
    return status


def reconstruct_high2g_new_spectrum(cube: FloatArray, step_um: float, start_um: float = 0.,
                                   maximum: float = 4095., unwrap_method: str = 'exe',
                                   window_size: int = 3,
                                   progress: Callable[[int], None] | None = None,
                                   config: High2GNewConfig | None = None,
                                   ) -> tuple[SpectrumResult, High2GNewDetails]:
    """正式分析与预览共用Metro前端；实际拟合点与检测频带分别保存。"""
    config = config or High2GNewConfig()
    if cube.ndim != 3 or not cube.size:
        raise High2GNewError('high2g-new需要三维真实扫描数据。')
    n = config.window_length(step_um, cube.shape[-1])
    if cube.shape[-1] < n:
        raise High2GNewError(f'high2g-new需要三维数据和至少{n}帧真实样本。')
    if not np.isfinite([step_um, start_um]).all() or step_um <= 0:
        raise High2GNewError('high2g-new需要有限起点和正扫描步长。')
    shape = cube.shape[:2]
    flat = cube.reshape(-1, cube.shape[-1])
    slope, intercept, peaks, powers = (np.full(len(flat), np.nan) for _ in range(4))
    references, differences = (np.zeros(len(flat)) for _ in range(2))
    valid = np.zeros(len(flat), dtype=bool)
    input_valid = valid.copy()
    left = np.zeros(len(flat), dtype=np.int64)
    right, difference_peaks = left.copy(), left.copy()
    starts = np.full(len(flat), -1, dtype=np.int64)
    ends = starts.copy()
    statuses = np.zeros(len(flat), dtype=np.uint8)
    fit_points = np.zeros(len(flat), dtype=np.int64)
    for begin in range(0, len(flat), BLOCK_PIXELS):
        end = min(len(flat), begin+BLOCK_PIXELS)
        samples = prepare_high2g_new_signals(flat[begin:end], maximum, step_um, config)
        b, a, p, ok, l, r, expanded, power, _ = fit_high2g_new_samples(samples, maximum, unwrap_method, config)
        slope[begin:end], intercept[begin:end], peaks[begin:end] = b, a, p
        powers[begin:end] = np.where(ok, power.max(axis=1), np.nan)
        valid[begin:end], left[begin:end], right[begin:end] = ok, l, r
        # 与Metro一致，以窗口的真实floor(N/2)样点为参考；完整扫描模式取记录中心。
        references[begin:end] = start_um+(np.maximum(samples.sample_frames[:, 0], 0)+n//2)*step_um
        fit_points[begin:end] = np.where(ok, np.isfinite(expanded).sum(1), 0)
        difference_peaks[begin:end] = np.where(samples.difference_max > 0,
            samples.peak_frames+1, 0)
        starts[begin:end] = np.where(samples.valid, samples.sample_frames[:, 0]+1, -1)
        ends[begin:end] = np.where(samples.valid, samples.sample_frames[:, -1]+1, -1)
        differences[begin:end] = samples.difference_max
        input_valid[begin:end] = samples.valid
        statuses[begin:end] = high2g_new_fit_status(samples, maximum, ok, l, r, power, config)
        if progress:
            progress(int(70*end/len(flat)))
    coarse = references+slope*n*step_um/(2*np.pi)
    phase = intercept+slope*peaks
    arrays = [a.reshape(shape) for a in (coarse, phase, slope, intercept, peaks, powers, valid, left, right)]
    front = SpectrumResult(*arrays, references.reshape(shape), n, step_um)
    details: High2GNewDetails = {
        'high2g_new_peak_frame_map': difference_peaks.reshape(shape),
        'high2g_new_window_start_map': starts.reshape(shape),
        'high2g_new_window_end_map': ends.reshape(shape),
        'high2g_new_difference_max_map': differences.reshape(shape),
        'high2g_new_peak_status_map': statuses.reshape(shape),
        'high2g_new_input_valid_mask': input_valid.reshape(shape),
        'high2g_new_total_frames': cube.shape[-1],
        'high2g_new_effective_frames': n, 'high2g_new_peak_search_scope': 'full_scan',
        'high2g_new_window_span_um': WINDOW_SPAN_UM,
        'high2g_new_power_threshold': high2g_new_power_threshold(maximum, config),
        'high2g_new_band_policy': 'automatic_threshold_contiguous',
        'high2g_new_input_policy': config.window_policy.value,
        'high2g_new_search_bins': config.search_bins(n),
        'high2g_new_fit_point_count_map': fit_points.reshape(shape),
        'high2g_new_fit_band_end_map': np.where(valid, left+fit_points-1, -1).reshape(shape),
        'high2g_new_difference_quantum': (8 if maximum <= 255 else 32)/config.native_gain if config.quantize_peak else 0.,
    }
    return front, details
