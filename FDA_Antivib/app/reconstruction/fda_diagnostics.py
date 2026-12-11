"""普通FDA像素诊断，复用计算前端的实际频带、展开及double拟合。"""
import numpy as np
from typing import TypedDict
from numpy.typing import NDArray

from app.reconstruction.fda_spectrum import centered_phase, fda_bins, fit_spectrum
from app.reconstruction.spectrum import FloatArray
from app.reconstruction.fda_input import prepare_samples
from app.reconstruction.fda_config import FdaConfig


class FdaPixelDiagnostics(TypedDict):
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
    fit_point_count: int
    phase_raw_y: FloatArray
    phase_unwrapped_y: FloatArray
    fit_mask_k_x: FloatArray
    fit_mask_phase_y: FloatArray
    fit_k_x: FloatArray
    fit_phase_y: FloatArray
    fit_valid: bool
    fft_length: int
    k0_index: int
    reference_origin_um: float


def pixel_diagnostics(cube: FloatArray, x: int, y: int, step: float, start: float, maximum: float,
                      config: FdaConfig = FdaConfig(), peak_frames: FloatArray | None = None,
                      input_valid: NDArray[np.bool_] | None = None) -> FdaPixelDiagnostics:
    raw = np.asarray(cube[y, x], dtype=float)
    prepared = prepare_samples(raw[None], step, config,
        None if peak_frames is None else np.array([peak_frames[y, x]]),
        None if input_valid is None else np.array([input_valid[y, x]]))
    count = prepared.count; bins = fda_bins(count, config.frequency_mode); step = abs(step)
    spectrum = np.conj(np.fft.rfft(prepared.signals[0]))
    fit = fit_spectrum(spectrum[None, bins], bins, 16*(config.minimum_modulation*maximum/100)**2, count)
    valid = bool(fit.valid[0] and prepared.valid[0])
    selected = np.isfinite(fit.phase[0]) & valid
    k = np.arange(len(spectrum))*np.pi/(count*step)
    amplitude = np.abs(spectrum)*2/count; amplitude[0] = 0.
    peak = float(fit.peak_bin[0]) if valid else -1.
    k0 = peak*np.pi/(count*step) if valid else float(k[bins[0]])
    original = np.angle(spectrum); original[np.abs(spectrum) == 0] = np.nan; original[0] = np.nan
    wrapped = centered_phase(spectrum, np.arange(len(spectrum)))
    wrapped[np.abs(spectrum) == 0] = np.nan
    unwrapped = np.full(len(spectrum), np.nan); unwrapped[bins[selected]] = fit.phase[0, selected]
    return {'x': x, 'y': y, 'signal_x': start+prepared.sample_frames[0]*step, 'signal_raw_y': prepared.signals[0],
            'signal_dc_y': prepared.signals[0]-prepared.signals[0].mean(), 'window_y': np.ones(count), 'signal_windowed_y': prepared.signals[0],
            'k_x': k, 'amplitude_y': amplitude, 'k0_x': k0, 'k0_y': float(np.interp(k0, k, amplitude)),
            'phase_original_y': original, 'fit_point_count': int(selected.sum()), 'phase_raw_y': wrapped,
            'phase_unwrapped_y': unwrapped, 'fit_mask_k_x': k[bins[selected]],
            'fit_mask_phase_y': fit.phase[0, selected], 'fit_k_x': k[bins[selected]],
            'fit_phase_y': fit.intercept[0]+fit.slope[0]*bins[selected], 'fit_valid': valid,
            'fft_length': count, 'k0_index': int(round(peak)),
            'reference_origin_um': start+int(prepared.base_frames[0])*step}
