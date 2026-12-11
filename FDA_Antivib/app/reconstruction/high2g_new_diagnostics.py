"""high2g-new按步长截取连续N帧，正式分析、公共K0和诊断共用前端。"""
from collections.abc import Callable
from typing import Literal

import numpy as np

from app.reconstruction.high2g_64_diagnostics import High2G64Pixel
from app.reconstruction.high2g_new import (
    DIFFERENCE_LAG, High2GNewDetails, High2GNewError, fit_high2g_new_samples,
    high2g_new_fit_status, high2g_new_power_threshold, prepare_high2g_new_signals,
    reconstruct_high2g_new_spectrum,
)
from app.reconstruction.spectrum import FloatArray
from app.reconstruction.high2g_new_config import High2GNewConfig
from numpy.typing import NDArray


class High2GNewPreview(High2GNewDetails):
    k_axis: FloatArray
    spectrum: FloatArray
    k0_value: float
    peak_index: int
    peak_value: float
    peak_prominence: float
    candidate_count: int
    fft_length: int
    window_name: str
    zero_padding_mode: str
    analysis_method: Literal['high2g-new']


class High2GNewPixel(High2G64Pixel):
    """共用连续窗口诊断字段，额外保存真实FFT输入供逐样本核对。"""
    fft_input_y: FloatArray
    window_wrapped: bool
    difference_quantum: float
    search_bins: NDArray[np.int64]
    detected_band_start: int
    detected_band_end: int


def preview_high2g_new(cube: FloatArray, step_um: float, maximum: float,
                      unwrap_method: str, window_size: int,
                      progress: Callable[[int], None] | None = None,
                      config: High2GNewConfig | None = None) -> High2GNewPreview:
    """全部有效像素的N点拟合决定公共K0；背景取相同逐像素连续原始窗口。"""
    front, details = reconstruct_high2g_new_spectrum(cube, step_um, maximum=maximum,
        unwrap_method=unwrap_method, window_size=window_size, progress=progress,config=config)
    if not front.valid.any():
        raise High2GNewError('high2g-new没有有效频谱像素，无法计算公共K0。')
    n = front.frame_count
    common = float(front.peak_bin[front.valid].mean())*np.pi/(n*step_um)
    indices = np.flatnonzero(front.valid.ravel())
    selected = indices[::max(1, int(np.ceil(len(indices)/2048)))]
    sampled = prepare_high2g_new_signals(cube.reshape(-1, cube.shape[-1])[selected], maximum, step_um,config).signals
    spectrum = np.median(np.abs(np.fft.rfft(sampled-sampled.mean(axis=1, keepdims=True), axis=1))*2/n, axis=0)
    k = np.arange(len(spectrum))*np.pi/(n*step_um)
    value = float(np.interp(common, k, spectrum))
    return {**details, 'k_axis':k, 'spectrum':spectrum, 'k0_value':common,
        'peak_index':int(round(common*n*step_um/np.pi)), 'peak_value':value,
        'peak_prominence':value, 'candidate_count':int(front.valid.sum()),
        'fft_length':n, 'window_name':'none', 'zero_padding_mode':'none',
        'analysis_method':'high2g-new'}


def pixel_high2g_new(cube: FloatArray, x: int, y: int, step_um: float,
                    start_um: float, maximum: float, unwrap_method: str,
                    window_size: int, config: High2GNewConfig | None = None) -> High2GNewPixel:
    """显示完整M帧差分与全局峰、按步长截取的连续N帧及无效原因。"""
    full = np.asarray(cube[y, x], dtype=float)
    config = config or High2GNewConfig()
    samples = prepare_high2g_new_signals(full[None], maximum, step_um,config)
    n = samples.signals.shape[-1]
    raw = samples.signals[0] if samples.valid[0] else np.array([], dtype=float)
    frames = samples.sample_frames[0] if samples.valid[0] else np.array([], dtype=np.int64)
    b, a, peak, valid, left, right, expanded, power, spectra = fit_high2g_new_samples(
        samples, maximum, unwrap_method,config)
    bins = config.search_bins(n)
    k = np.arange(spectra.shape[-1])*np.pi/(n*step_um)
    good = np.isfinite(expanded[0]) & valid[0]
    amplitude = np.abs(spectra[0])*2/n if samples.valid[0] else np.full(len(k), np.nan)
    amplitude[0] = 0.
    center = ((-1.)**np.arange(len(k)) if n % 2 == 0 else
              np.exp(-2j*np.pi*np.arange(len(k))*(n//2)/n))
    wrapped = np.angle(spectra[0]*center)
    wrapped[np.abs(spectra[0]) == 0] = np.nan
    expanded_samples = expanded[0]
    expanded_display = np.full(len(k), np.nan)
    expanded_display[bins[good]] = expanded_samples[good]
    original_phase = np.angle(spectra[0])
    original_phase[np.abs(spectra[0]) == 0] = np.nan
    original_phase[0] = np.nan
    difference = np.full(len(full), np.nan)
    difference[DIFFERENCE_LAG:] = full[DIFFERENCE_LAG:]-full[:-DIFFERENCE_LAG]
    quantum = (8 if maximum <= 255 else 32)/config.native_gain if config.quantize_peak else 0.
    if quantum:
        difference = np.floor(difference/quantum)*quantum
    k0 = float(peak[0]*np.pi/(n*step_um)) if valid[0] else np.nan
    signal_x = start_um+frames*step_um
    return {'x':x, 'y':y, 'signal_x':signal_x, 'signal_raw_y':raw, 'signal_dc_y':raw-raw.mean() if len(raw) else raw,
        'window_y':np.ones(len(raw)), 'signal_windowed_y':raw, 'fft_input_y':raw,
        'k_x':k, 'amplitude_y':amplitude, 'k0_x':k0,
        'k0_y':float(np.interp(k0, k, amplitude)) if valid[0] else np.nan,
        'phase_original_y':original_phase, 'phase_raw_y':wrapped, 'phase_unwrapped_y':expanded_display,
        'fit_point_count':int(good.sum()), 'fit_mask_k_x':k[bins[good]],
        'fit_mask_phase_y':expanded_samples[good].astype(float), 'fit_k_x':k[bins[good]],
        'fit_phase_y':a[0]+b[0]*bins[good], 'fit_valid':bool(valid[0]), 'fft_length':n,
        'k0_index':int(round(peak[0])) if valid[0] else -1,
        'reference_origin_um':start_um+(max(int(samples.sample_frames[0,0]),0)+n//2)*step_um,
        'difference_peak_frame':int(samples.peak_frames[0])+1 if samples.difference_max[0] > 0 else 0,
        'difference_lag_frames':DIFFERENCE_LAG, 'difference_max':float(samples.difference_max[0]),
        'power_threshold':high2g_new_power_threshold(maximum,config),
        'difference_quantum':quantum, 'search_bins':bins,
        'detected_band_start':int(left[0]), 'detected_band_end':int(right[0]),
        'window_start_frame':int(frames[0])+1 if len(frames) else -1,
        'window_end_frame':int(frames[-1])+1 if len(frames) else -1,
        'peak_status':int(high2g_new_fit_status(samples, maximum, valid, left, right, power,config)[0]),
        'sample_frames':frames+1, 'window_wrapped':False,
        'full_signal_x':start_um+np.arange(len(full))*step_um,
        'full_signal_y':full, 'difference_y':difference, 'analysis_method':'high2g-new'}
