"""High2G-64 正式分析、公共 K0 预览和像素诊断共用同一前端。"""
from collections.abc import Callable
from typing import Final, NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.high2g_64 import (
    FFT_LENGTH, DIFFERENCE_LAG, High2G64Details, High2G64Error, fit_high2g_64_samples,
    high2g64_fit_status, high2g64_power_threshold, prepare_high2g_64_signals,
    reconstruct_high2g_64_spectrum,
)
from app.reconstruction.spectrum import FloatArray

PREVIEW_PIXELS: Final = 2048


class High2G64Preview(High2G64Details):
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


class High2G64Pixel(TypedDict):
    x: int
    y: int
    signal_x: FloatArray
    signal_raw_y: FloatArray
    signal_dc_y: FloatArray
    window_y: FloatArray
    signal_windowed_y: FloatArray
    k_x: FloatArray
    amplitude_y: FloatArray
    k0_x: float
    k0_y: float
    phase_original_y: FloatArray
    phase_raw_y: FloatArray
    phase_unwrapped_y: FloatArray
    fit_point_count: int
    fit_mask_k_x: FloatArray
    fit_mask_phase_y: FloatArray
    fit_k_x: FloatArray
    fit_phase_y: FloatArray
    fit_valid: bool
    fft_length: int
    k0_index: int
    reference_origin_um: float
    difference_peak_frame: int
    difference_lag_frames: int
    difference_max: float
    power_threshold: float
    window_start_frame: int
    window_end_frame: int
    peak_status: int
    sample_frames: NDArray[np.int64]
    full_signal_x: FloatArray
    full_signal_y: FloatArray
    difference_y: FloatArray
    automatic_power_band: NotRequired[bool]
    frequency_window_size: NotRequired[int]
    analysis_method: str


def preview_high2g_64(cube: FloatArray, step_um: float, maximum: float,
                     unwrap_method: str, window_size: int,
                     progress: Callable[[int], None] | None = None,
                     automatic_power_band: bool = True) -> High2G64Preview:
    """公共值由所有有效像素求均值；背景曲线来自相同的逐像素64帧窗口。"""
    front, details = reconstruct_high2g_64_spectrum(cube, step_um, maximum=maximum,
        unwrap_method=unwrap_method, window_size=window_size, progress=progress,
        automatic_power_band=automatic_power_band)
    if not front.valid.any():
        raise High2G64Error('High2G-64 没有有效频谱像素，无法计算公共K0。')
    common = float(front.peak_bin[front.valid].mean())*np.pi/(FFT_LENGTH*step_um)
    indices = np.flatnonzero(front.valid.ravel())
    selected = indices[::max(1, int(np.ceil(len(indices)/PREVIEW_PIXELS)))]
    flat = cube.reshape(-1, cube.shape[-1])
    # 正式前端筛选有效像素后，诊断仍复用相同的连续原始64帧。
    sampled = prepare_high2g_64_signals(flat[selected], maximum).signals
    spectrum = np.median(np.abs(np.fft.rfft(sampled-sampled.mean(axis=1, keepdims=True), axis=1))*2/FFT_LENGTH, axis=0)
    k = np.arange(len(spectrum))*np.pi/(FFT_LENGTH*step_um)
    value = float(np.interp(common, k, spectrum))
    return {'k_axis':k, 'spectrum':spectrum, 'k0_value':common,
        'peak_index':int(round(common*FFT_LENGTH*step_um/np.pi)),
        'peak_value':value, 'peak_prominence':value, 'candidate_count':int(front.valid.sum()),
        'fft_length':FFT_LENGTH, 'window_name':'none', 'zero_padding_mode':'none', **details}


def pixel_high2g_64(cube: FloatArray, x: int, y: int, step_um: float,
                   start_um: float, maximum: float, unwrap_method: str, window_size: int,
                   automatic_power_band: bool = True) -> High2G64Pixel:
    """诊断显示固定两帧原始差分、连续窗口和各阶段无效原因。"""
    full = np.asarray(cube[y, x], dtype=float)
    prepared = prepare_high2g_64_signals(full[None, :], maximum)
    lag = DIFFERENCE_LAG
    difference = np.full(len(full), np.nan)
    difference[lag:] = full[lag:]-full[:-lag]
    b, a, peak, valid, left, right, expanded, power, spectra = fit_high2g_64_samples(
        prepared, maximum, unwrap_method, window_size, automatic_power_band)
    bins = np.arange(2, FFT_LENGTH//2)
    k = np.arange(FFT_LENGTH//2+1)*np.pi/(FFT_LENGTH*step_um)
    good = np.isfinite(expanded[0]) & valid[0]
    raw = prepared.signals[0] if prepared.valid[0] else np.array([], dtype=float)
    frames = prepared.sample_frames[0] if prepared.valid[0] else np.array([], dtype=int)
    amplitude = np.abs(spectra[0])*2/FFT_LENGTH if prepared.valid[0] else np.full(len(k), np.nan)
    amplitude[0] = 0.
    wrapped = np.angle(spectra[0]*(-1.)**np.arange(len(k)))
    wrapped[np.abs(spectra[0]) == 0] = np.nan
    expanded_display = np.full(len(k), np.nan)
    expanded_samples = expanded[0]+np.pi*bins if unwrap_method == 'unwrap1' else expanded[0]
    expanded_display[bins[good]] = expanded_samples[good]
    original = np.angle(spectra[0])
    original[np.abs(spectra[0]) == 0] = np.nan
    original[0] = np.nan
    k0 = float(peak[0]*np.pi/(FFT_LENGTH*step_um)) if valid[0] else np.nan
    return {'x':x, 'y':y, 'signal_x':start_um+frames*step_um, 'signal_raw_y':raw,
        'signal_dc_y':raw-raw.mean() if len(raw) else raw, 'window_y':np.ones(len(raw)),
        'signal_windowed_y':raw, 'k_x':k, 'amplitude_y':amplitude,
        'k0_x':k0, 'k0_y':float(np.interp(k0, k, amplitude)) if valid[0] else np.nan,
        'phase_original_y':original, 'phase_raw_y':wrapped, 'phase_unwrapped_y':expanded_display,
        'fit_point_count':int(good.sum()), 'fit_mask_k_x':k[bins[good]],
        'fit_mask_phase_y':expanded_samples[good].astype(float), 'fit_k_x':k[bins[good]],
        'fit_phase_y':a[0]+b[0]*bins[good], 'fit_valid':bool(valid[0]),
        'fft_length':FFT_LENGTH, 'k0_index':int(round(peak[0])) if valid[0] else -1,
        'reference_origin_um':start_um+float(prepared.peak_frames[0])*step_um,
        'difference_peak_frame':int(prepared.peak_frames[0])+1 if prepared.difference_max[0] > 0 else 0,
        'difference_lag_frames':lag,
        'difference_max':float(prepared.difference_max[0]), 'power_threshold':high2g64_power_threshold(maximum),
        'window_start_frame':int(frames[0])+1 if len(frames) else -1,
        'window_end_frame':int(frames[-1])+1 if len(frames) else -1,
        'peak_status':int(high2g64_fit_status(prepared, maximum, valid, left, right, power)[0]),
        'sample_frames':frames+1,
        'automatic_power_band':automatic_power_band,
        'frequency_window_size':window_size,
        'full_signal_x':start_um+np.arange(len(full))*step_um, 'full_signal_y':full,
        'difference_y':difference, 'analysis_method':'high2g-64'}
