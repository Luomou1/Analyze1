"""ModelFit振动补偿：公共帧相位、全像素模型再拟合及FDA级次恢复。"""

from dataclasses import dataclass

import numpy as np

from app.reconstruction.metro.model_cycle import ModelScan, estimate_motion, sample_indices
from app.reconstruction.metro.model_math import fit_linear, residual_correction
from app.reconstruction.metro.spectral import Progress, reconstruct_front
from app.reconstruction.metro.config import AnalysisConfig
from app.reconstruction.metro.errors import ErrorCode, MetroError
from app.reconstruction.metro.types import DiagnosticValue, FloatArray
from app.reconstruction.fda_orders import fringe_order_analysis
from app.reconstruction.spectrum import SpectrumResult


@dataclass(frozen=True, slots=True)
class ModelResult:
    height_um: FloatArray
    coarse_um: FloatArray
    front: SpectrumResult
    diagnostics: dict[str, DiagnosticValue]


def fit_surface(signals: FloatArray, peaks: np.ndarray, valid: np.ndarray,
                length: int, scan: ModelScan, config: AnalysisConfig,
                progress: Progress | None) -> tuple[FloatArray, FloatArray, dict[str, FloatArray]]:
    count = len(signals)
    coarse = np.full(count, np.nan); fine = coarse.copy()
    fields = {name: coarse.copy() for name in ("model_phase_rad", "model_amplitude", "model_background", "model_residual")}
    average = float(np.diff(scan.time).mean())
    for first in range(0, count, 512):
        if progress:
            progress(65+int(25*first/count), "ModelFit逐像素重拟合")
        chosen = np.arange(first, min(first+512, count))[valid[first:first+512]]
        if not len(chosen):
            continue
        p = peaks[chosen]
        indices = sample_indices(p, signals.shape[1], length)
        sample = np.take_along_axis(signals[chosen], indices, axis=1)
        local = scan.time[indices]
        eta = np.zeros(len(chosen))
        base = scan.time[p]
        for _ in range(10):
            fitted = fit_linear(sample, local, base+eta, np.full(len(chosen), scan.sigma), scan.quadratic, scan.cubic)
            change = residual_correction(sample, local, fitted, scan.quadratic, scan.cubic)[:, 0]
            eta = np.clip(eta+np.clip(change, -2*np.pi, 2*np.pi), -length/2*average, length/2*average)
            if np.max(np.abs(change)) < .001:
                break
        fitted = fit_linear(sample, local, base+eta, np.full(len(chosen), scan.sigma), scan.quadratic, scan.cubic)
        accepted = fitted.valid & (fitted.amplitude > config.maximum*config.modulation_percent/100)
        good = chosen[accepted]
        coarse[good] = config.start_um+fitted.center[accepted]*config.step_um/average
        fine[good] = config.start_um-fitted.phase[accepted]*config.step_um/average
        fields["model_phase_rad"][good] = fitted.phase[accepted]
        fields["model_amplitude"][good] = fitted.amplitude[accepted]
        fields["model_background"][good] = fitted.background[accepted]
        fields["model_residual"][good] = np.sqrt(np.mean((sample-fitted.predicted)**2, axis=1))[accepted]
    return coarse, fine, fields


def reconstruct_model(cube: FloatArray, config: AnalysisConfig,
                      progress: Progress | None = None) -> ModelResult:
    initial = reconstruct_front(cube, config,
        (lambda value, message: progress(int(value*.2), message)) if progress else None)
    front = initial.spectrum
    flat = cube.reshape(-1, cube.shape[-1])
    eligible = np.flatnonzero(front.valid.ravel())
    if len(eligible) < 8:
        raise MetroError(ErrorCode.MOTION, "ModelFit初始有效像素不足8个。")
    stride = max(1, len(flat)//config.model_candidates)
    representatives = eligible[::stride]
    peaks = initial.peaks.ravel()
    length = config.window_length(cube.shape[-1])
    common_k0 = float(front.peak_bin[front.valid].mean())*np.pi/(front.frame_count*config.step_um)
    scan = estimate_motion(flat[representatives].astype(float), peaks[representatives],
                            length, config, common_k0, progress)
    coarse, fine, fields = fit_surface(flat, peaks, front.valid.ravel(), length, scan, config, progress)
    coarse = coarse.reshape(cube.shape[:2]); fine = fine.reshape(cube.shape[:2])
    average = float(np.diff(scan.time).mean())
    # 每像素条纹周期来自同一前端有效峰频公共K0，不再假定名义波长。
    period = np.pi/common_k0
    orders = fringe_order_analysis(coarse, fine, period)
    nominal = config.start_um+np.arange(cube.shape[-1])*config.step_um
    coordinate = config.start_um+scan.time*config.step_um/average
    diagnostics: dict[str, DiagnosticValue] = {
        "scan_positions_raw_um": nominal, "scan_positions_used_um": coordinate,
        "scan_position_correction_um": coordinate-nominal,
        "scan_step_used_um": np.diff(coordinate), "scan_step_confidence": scan.confidence,
        "model_reference_count": len(representatives), "model_sigma_rad": scan.sigma,
        "model_quadratic": scan.quadratic, "model_cubic": scan.cubic,
        "model_iteration_history": scan.history, "model_frame_residual": scan.residual,
        "model_frame_pixel_count": scan.counts, "height_period_nm": period*1000,
        "model_common_k0_rad_per_um": common_k0,
        "peak_frame": initial.peaks.astype(float), "window_start_frame": initial.starts.astype(float),
        "search_bins": initial.bins.astype(float), "power_threshold": initial.threshold,
        "model_coarse_um": coarse, "spectrum_role": "ModelFit初始定位频谱",
    }
    diagnostics.update({name: values.reshape(cube.shape[:2]) for name, values in fields.items()})
    return ModelResult(orders.height_um, coarse, front, diagnostics)
