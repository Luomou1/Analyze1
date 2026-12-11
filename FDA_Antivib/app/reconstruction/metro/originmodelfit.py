"""originmodelfit：独立的原厂模型计算链与公共K0输入接入。"""

from dataclasses import dataclass

import numpy as np

from app.reconstruction.metro.origin_model_cycle import ModelScan, estimate_motion
from app.reconstruction.metro.origin_model_initial import (
    BUFFER_LENGTH, buffer_eligible, representative_indices,
)
from app.reconstruction.metro.origin_model_final import fit_final
from app.reconstruction.metro.spectral import Progress
from app.reconstruction.metro.config import AnalysisConfig
from app.reconstruction.metro.errors import ErrorCode, MetroError
from app.reconstruction.metro.types import DiagnosticValue, FloatArray
from app.reconstruction.metro.peaks import extract_windows, find_peaks
from app.reconstruction.fda_orders import fringe_order_analysis
from app.reconstruction.spectrum import SpectrumResult


@dataclass(frozen=True, slots=True)
class ModelResult:
    height_um: FloatArray
    coarse_um: FloatArray
    front: SpectrumResult | None
    diagnostics: dict[str, DiagnosticValue]


def fit_surface(signals: FloatArray, peaks: np.ndarray, valid: np.ndarray,
                scan: ModelScan, config: AnalysisConfig,
                progress: Progress | None) -> tuple[FloatArray, FloatArray, dict[str, FloatArray]]:
    count = len(signals)
    coarse = np.full(count, np.nan); fine = coarse.copy()
    fields = {name: coarse.copy() for name in ("model_phase_rad", "model_amplitude", "model_background", "model_residual")}
    # DE370读+518（SwliProperties+38，名义增量）；48B50读平均增量用于移动窗口。
    scale = config.step_um/scan.nominal_increment
    contrast = 2*config.maximum*config.modulation_percent/100
    for first in range(0, count, 512):
        if progress:
            progress(65+int(25*first/count), "originmodelfit逐像素重拟合")
        chosen = np.arange(first, min(first+512, count))[valid[first:first+512]]
        if not len(chosen):
            continue
        p = peaks[chosen]
        prepared = extract_windows(signals[chosen], p, BUFFER_LENGTH)
        fitted = fit_final(prepared.signals, p, scan, contrast)
        # DDF40明确设置2*m*最大强度/100，DDD70比较时采用>=。
        accepted = fitted.valid & (fitted.amplitude >= contrast)
        good = chosen[accepted]
        coarse[good] = config.start_um+fitted.center[accepted]*scale
        fine[good] = config.start_um-fitted.phase[accepted]*scale
        fields["model_phase_rad"][good] = fitted.phase[accepted]
        fields["model_amplitude"][good] = fitted.amplitude[accepted]
        fields["model_background"][good] = fitted.background[accepted]
        fields["model_residual"][good] = np.sqrt(fitted.residual[accepted])
    return coarse, fine, fields


def reconstruct_model(cube: FloatArray, config: AnalysisConfig,
                      progress: Progress | None = None,
                      common_k0: float | None = None) -> ModelResult:
    flat = cube.reshape(-1, cube.shape[-1])
    # 原厂消费上游峰图；这里仅做已获用户授权的不量化固定两帧寻峰，不加High2G资格。
    found = find_peaks(flat)
    peaks = found.frames
    representatives = representative_indices(peaks, cube.shape[-1])
    if not len(representatives):
        raise MetroError(ErrorCode.MOTION, "没有满足原厂64点提取缓冲边界的代表像素。")
    scan = estimate_motion(flat[representatives].astype(float), peaks[representatives],
                           BUFFER_LENGTH, config, progress, common_k0)
    eligible = (found.contrast > 0) & buffer_eligible(peaks, cube.shape[-1])
    coarse, fine, fields = fit_surface(flat, peaks, eligible, scan, config, progress)
    coarse = coarse.reshape(cube.shape[:2]); fine = fine.reshape(cube.shape[:2])
    # 原厂默认delta=π/2时为4s；公共K0输入适配必须使周期和相位尺度一致。
    period = 2*np.pi*config.step_um/scan.nominal_increment
    orders = fringe_order_analysis(coarse, fine, period)
    nominal = config.start_um+np.arange(cube.shape[-1])*config.step_um
    coordinate = config.start_um+scan.time*config.step_um/scan.average
    diagnostics: dict[str, DiagnosticValue] = {
        "scan_positions_raw_um": nominal, "scan_positions_used_um": coordinate,
        "scan_position_correction_um": coordinate-nominal,
        "scan_step_used_um": np.diff(coordinate), "scan_step_confidence": scan.confidence,
        "model_reference_count": len(representatives), "model_sigma_rad": scan.sigma,
        "model_quadratic": scan.quadratic, "model_cubic": scan.cubic,
        "model_iteration_history": scan.history, "model_frame_residual": scan.residual,
        "model_frame_pixel_count": scan.counts, "height_period_nm": period*1000,
        "peak_frame": peaks.reshape(cube.shape[:2]).astype(float),
        "window_start_frame": (peaks-BUFFER_LENGTH//2).reshape(cube.shape[:2]).astype(float),
        "model_coarse_um": coarse, "model_buffer_length": BUFFER_LENGTH,
        "model_window_length": scan.length, "model_average_increment_rad": scan.average,
        "model_nominal_increment_rad": scan.nominal_increment,
        "model_common_k0_rad_per_um": common_k0 or 0.,
        "model_carrier_policy": "局部有效峰频均值公共K0" if common_k0 is not None else "原厂缺省π/2",
        "model_input_resampled": 0,
        "model_converged": int(scan.history[-1, 1] < .002),
        "model_reference_modulation_percent": config.modulation_percent,
        "model_valid_frames": scan.valid_frames.astype(float),
        "model_input_peak_policy": "用户指定固定两帧正差分、不量化；原厂上游峰图接入尚未认证",
        "model_native_whole_pipeline_verified": 0,
    }
    diagnostics.update({name: values.reshape(cube.shape[:2]) for name, values in fields.items()})
    return ModelResult(orders.height_um, coarse, None, diagnostics)
