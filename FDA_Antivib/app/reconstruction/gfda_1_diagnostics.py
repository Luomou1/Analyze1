"""GFDA-1 的诊断只读取正式运行保存的窗口和坐标快照。"""
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict, Unpack

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.gfda_1 import Gfda1Details
from app.reconstruction.gfda_1_config import Gfda1Config
from app.reconstruction.gfda_1_spectrum import fit_centered, window_spectrum
from app.reconstruction.gfda_diagnostics import PixelDiagnostic
from app.reconstruction.spectrum import FloatArray


class Gfda1Snapshot(Gfda1Details):
    fft_length: int
    valid_mask: NDArray[np.bool_]
    reference_origin_um: FloatArray
    peak_bin_map: FloatArray
    fit_intercept_map: FloatArray
    fit_slope_map: FloatArray


class Gfda1Pixel(PixelDiagnostic):
    analysis_method: str
    gfda_1_spectrum_mode: str
    gfda_1_frontend: str
    gfda_1_fit_mode: str
    full_signal_x: FloatArray
    full_signal_y: FloatArray
    window_start_frame: int
    window_end_frame: int


class Gfda1PreviewOptions(TypedDict, total=False):
    start_um: float
    maximum_scan_value: float
    window_size: int
    gfda_1_config: Gfda1Config | None
    gfda_calibration_path: str | Path | None
    progress: Callable[[int], None] | None


class Gfda1Preview(TypedDict):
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
    gfda_applied: bool
    analysis_method: str
    gfda_scan_k0: float
    gfda_1_config: Gfda1Config
    gfda_1_frontend: str
    gfda_1_spectrum_mode: str
    gfda_1_fit_mode: str


def pixel_diagnostics(cube: FloatArray, x: int, y: int, result: Gfda1Snapshot) -> Gfda1Pixel:
    """复算该像素的展示频谱；拟合直线读取正式保存的斜率和截距。"""
    raw = np.asarray(cube[y, x], dtype=float)
    positions = np.asarray(result['scan_positions_used_um'], dtype=float)
    n = int(result['fft_length'])
    step = float(result['gfda_nominal_step_um'])
    bins = np.asarray(result['gfda_inverse_bins'], dtype=np.int64)
    start = int(result['gfda_1_window_start_map'][y, x])
    reference = float(result['reference_origin_um'][y, x])
    config: Gfda1Config = result['gfda_1_config']
    k = np.arange(n//2+1)*np.pi/(n*step)
    valid = bool(result['valid_mask'][y, x])
    centered = np.full(len(k), np.nan+1j*np.nan)
    original = centered.copy()
    phase = np.full(len(k), np.nan)
    good = np.zeros(len(bins), dtype=bool)
    if start >= 0:
        spectrum = window_spectrum(raw, positions, start, n, bins, step, reference)
        centered[bins], original[bins] = spectrum.centered, spectrum.original
        fit = fit_centered(spectrum.centered[None], bins, n,
            float(result['gfda_maximum']), int(result['gfda_window_size']), config.fit_mode)
        good = np.isfinite(fit.unwrapped[0]) & valid
        phase[bins[good]] = fit.unwrapped[0, good]
    samples = raw[start:start+n] if start >= 0 else np.array([])
    coords = positions[start:start+n] if start >= 0 else np.array([])
    peak = float(result['peak_bin_map'][y, x])
    k0 = peak*np.pi/(n*step) if valid else np.nan
    amplitude = np.abs(centered)*2/n
    a, b = float(result['fit_intercept_map'][y, x]), float(result['fit_slope_map'][y, x])
    return {'x': x, 'y': y, 'analysis_method': 'gfda_1',
        'gfda_1_spectrum_mode': config.spectrum_mode.value,
        'gfda_1_frontend': config.frontend.value,
        'gfda_1_fit_mode': config.fit_mode.value,
        'signal_x': coords, 'signal_raw_y': samples,
        'signal_dc_y': samples-np.median(samples) if samples.size else samples,
        'full_signal_x': positions, 'full_signal_y': raw,
        'window_y': np.ones(len(samples)), 'signal_windowed_y': samples,
        'k_x': k, 'amplitude_y': amplitude, 'k0_x': k0,
        'k0_y': float(np.interp(k0, k, amplitude)) if valid else np.nan,
        'phase_original_y': np.angle(original), 'phase_raw_y': np.angle(centered),
        'phase_unwrapped_y': phase, 'fit_point_count': int(good.sum()),
        'fit_mask_k_x': k[bins[good]], 'fit_mask_phase_y': phase[bins[good]],
        'fit_k_x': k[bins[good]], 'fit_phase_y': a+b*bins[good],
        'fit_valid': valid, 'fft_length': n, 'k0_index': int(round(peak)) if valid else -1,
        'reference_origin_um': reference, 'window_start_frame': start+1 if start >= 0 else -1,
        'window_end_frame': start+n if start >= 0 else -1}


def preview_spectrum(cube: FloatArray, step: float,
                     **options: Unpack[Gfda1PreviewOptions]) -> Gfda1Preview:
    """按正式轨迹和窗口，在共同物理网格上汇总频谱振幅。"""
    from app.reconstruction.engine import analyze
    from app.reconstruction.gfda_inverse import spectral_operator
    result = analyze(cube, step, mode='gfda_1',
        start_um=options.get('start_um', 0.), maximum=options.get('maximum_scan_value', 4095.),
        window_size=options.get('window_size', 3), gfda_1_config=options.get('gfda_1_config'),
        gfda_calibration_path=options.get('gfda_calibration_path'), progress=options.get('progress'))
    n = result['fft_length']
    bins = result['gfda_inverse_bins']
    indices = np.flatnonzero(result['valid_mask'].ravel())
    indices = indices[::max(1, int(np.ceil(len(indices)/2048)))]
    flat = cube.reshape(-1, cube.shape[-1])
    starts = result['gfda_1_window_start_map'].ravel()[indices]
    # 按窗口起点分组，避免逐像素重复分解同一轨迹算子。
    amplitude = np.empty((len(indices), len(bins)))
    positions = result['scan_positions_used_um']
    for start in np.unique(starts):
        selected = np.flatnonzero(starts == start)
        signals = flat[indices[selected], start:start+n].astype(float)
        signals -= np.median(signals, axis=1, keepdims=True)
        coords = positions[start:start+n]
        amplitude[selected] = np.abs(signals@spectral_operator(coords-coords[0], bins, step))*2/n
    spectrum = np.full(n//2+1, np.nan)
    spectrum[bins] = np.median(amplitude, axis=0)
    spectrum[0] = 0.
    k = np.arange(len(spectrum))*np.pi/(n*step)
    k0 = result['k0_value']
    value = float(np.interp(k0, k, spectrum))
    return {'k_axis': k, 'spectrum': spectrum, 'k0_value': k0,
        'peak_index': int(round(k0*n*step/np.pi)), 'peak_value': value,
        'peak_prominence': value, 'candidate_count': int(result['valid_mask'].sum()),
        'fft_length': n, 'window_name': 'GFDA-1 实际坐标', 'zero_padding_mode': 'none',
        'gfda_applied': True, 'analysis_method': 'gfda_1',
        'gfda_1_config': result['gfda_1_config'],
        'gfda_scan_k0': result['gfda_scan_k0'],
        'gfda_1_frontend': result['gfda_1_frontend'],
        'gfda_1_spectrum_mode': result['gfda_1_spectrum_mode'],
        'gfda_1_fit_mode': result['gfda_1_fit_mode']}
