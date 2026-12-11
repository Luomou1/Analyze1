"""Core FDA 默认 FringeOrderAnalysis mode=2，0xE6330 / 0xE4CA0。"""
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
from scipy.ndimage import convolve
from numpy.typing import NDArray

from app.reconstruction.fda_connection import connect_gap
from app.reconstruction.fda_config import FdaConfig
from app.reconstruction.fda_spectrum import FdaSpectrum
from app.reconstruction.spectrum import FloatArray, SpectrumResult


@dataclass(frozen=True, slots=True)
class FdaOrders:
    height_um: FloatArray
    reference_um: FloatArray
    aligned_um: FloatArray
    connected_gap_um: FloatArray
    merit_um: FloatArray
    model_gap_um: FloatArray
    average_gap_um: float


class FdaDiagnostics(TypedDict):
    fda_fringe_mode: int
    height_period_nm: float
    fda_average_gap_nm: float
    fda_phase_bias_rad: float
    fda_reference_nm: FloatArray
    fda_connected_gap_nm: FloatArray
    fda_merit_nm: FloatArray
    fda_model_gap_nm: FloatArray
    postprocessing: str


def align_period(values: FloatArray, reference: FloatArray, period: float) -> FloatArray:
    """只加减整数周期；原厂保留恰好 ±L/2 的边界。"""
    delta = values-reference
    turns = np.where(delta > period/2, np.ceil((delta-period/2)/period),
                     np.where(delta < -period/2, np.floor((delta+period/2)/period), 0.))
    return values-turns*period


def prefilter(coarse: FloatArray, period: float, filter_type: int = 0) -> FloatArray:
    """Core -1不滤波，0/1/2对应3/5/7点等权核；仅3点分支限幅。"""
    if filter_type == -1:
        return coarse.copy()
    valid = np.isfinite(coarse)
    width = 3+2*filter_type
    kernel = np.ones((width, width))
    total = convolve(np.where(valid, coarse, 0.), kernel, mode="constant", cval=0.)
    count = convolve(valid.astype(float), kernel, mode="constant", cval=0.)
    average = np.full(coarse.shape, np.nan)
    np.divide(total, count, out=average, where=valid & (count > 0))
    return coarse+np.clip(average-coarse, -period/4, period/4) if filter_type == 0 else average


def _fit_gap(reference: FloatArray, observed: FloatArray, merit: FloatArray, valid: NDArray[np.bool_]) -> FloatArray:
    y, x = np.indices(reference.shape, dtype=float)
    target = observed[valid]
    maximum = max(.001, float(np.nanmax(merit)))
    weights = np.where(np.isfinite(merit[valid]), (maximum-.9*merit[valid])/maximum, .1)
    basis = np.column_stack((np.ones(valid.sum()), x[valid], y[valid], reference[valid]))
    flat = np.ptp(reference[valid]) < 1e-5
    columns = 3 if flat else 4
    coefficients = np.zeros(4)
    if np.sum(target**2) >= 1e-5:
        design = basis[:, :columns]
        try:
            coefficients[:columns] = np.linalg.solve(design.T@(weights[:, None]*design), design.T@(weights*target))
        except np.linalg.LinAlgError as error:
            raise ValueError("普通FDA级次空间模型奇异，无法确定条纹级次。") from error
    model = basis@coefficients
    prediction = model+weights.mean()*weights**2*(target-model)
    result = np.full(reference.shape, np.nan); result[valid] = prediction
    return result


def _global_order(height: FloatArray, reference: FloatArray, average_gap: float, period: float) -> FloatArray:
    """0xE3770使用GetMean，并保留两次减average_gap的原厂顺序。"""
    delta = float(np.nanmean(height)-np.nanmean(reference)-average_gap)
    adjusted = float(align_period(np.array([delta]), np.array([average_gap]), period)[0])
    return height+(adjusted-delta)


def fringe_order_analysis(coarse: FloatArray, fine: FloatArray, period: float,
                         config: FdaConfig = FdaConfig()) -> FdaOrders:
    """预滤波、圆周均值、浮点连接和4参数加权模型，最终只改变整数级次。"""
    if coarse.ndim != 2 or fine.shape != coarse.shape or not np.isfinite(period) or period <= 0:
        raise ValueError("普通FDA需要等形二维粗/细位置和正周期。")
    valid = np.isfinite(coarse) & np.isfinite(fine)
    if not valid.any():
        raise ValueError("普通FDA没有有效位置。")
    empty = np.full(coarse.shape, np.nan)
    if config.fringe_mode == -1:
        return FdaOrders(coarse.copy(), coarse.copy(), fine.copy(), empty, empty, empty, 0.)
    if config.fringe_mode == 4:
        from app.reconstruction.fda_connect_simple import connect_phase
        connection = connect_phase(fine, valid, period, config)
        if not np.isfinite(connection.connected).any():
            raise ValueError('普通FDA没有可连接的级次参考区域（原厂状态6）。')
        height = _global_order(connection.connected, coarse, 0., period)
        return FdaOrders(height, coarse.copy(), fine.copy(), connection.connected, connection.merit, empty, 0.)
    reference = prefilter(np.where(valid, coarse, np.nan), period, config.prefilter)
    angles = (fine[valid]-reference[valid])*2*np.pi/period
    average_gap = float(np.arctan2(np.sin(angles).sum(), np.cos(angles).sum())*period/(2*np.pi))
    aligned = align_period(np.where(valid, fine, np.nan), reference+average_gap, period)
    if config.fringe_mode == 1:
        return FdaOrders(aligned, reference, aligned, empty, empty, empty, average_gap)
    connection = connect_gap(aligned-reference, valid, period, config.gap_threshold_percent)
    connected = connection.connected.copy()
    accepted = connection.labels >= 0
    if not accepted.any():
        raise ValueError("普通FDA没有可连接的级次参考区域（原厂状态6）。")
    count = int(connection.labels.max())+1
    totals = np.bincount(connection.labels[accepted], weights=connected[accepted], minlength=count)
    sizes = np.bincount(connection.labels[accepted], minlength=count)
    means = totals/sizes
    corrections = align_period(means, np.full(count, average_gap), period)-means
    connected[accepted] += corrections[connection.labels[accepted]]
    observed = np.where(accepted, connected, np.nanmean(connected))
    if config.fringe_mode == 3:
        # PolyFitter::SetFitType(3)的MakeCoef分支生成3×3方程，基为常数/x/y。
        y, x = np.indices(reference.shape, dtype=float)
        basis = np.column_stack((np.ones(valid.sum()), x[valid], y[valid]))
        coefficients = np.linalg.solve(basis.T@basis, basis.T@observed[valid])
        prediction = np.full(reference.shape, np.nan); prediction[valid] = basis@coefficients
    else:
        prediction = _fit_gap(reference, observed, connection.merit, valid)
    height = (coarse+prediction if config.fringe_mode == 5
              else _global_order(align_period(aligned, reference+prediction, period), reference, average_gap, period))
    return FdaOrders(height, reference, aligned, connected, connection.merit, prediction, average_gap)


def reconstruct_fda(front: SpectrumResult, config: FdaConfig = FdaConfig()) -> tuple[FloatArray, FdaDiagnostics]:
    mean_peak = float(front.peak_bin[front.valid].mean())
    period = front.frame_count*front.step_um/mean_peak
    factor = front.frame_count*front.step_um/(2*np.pi)
    origin = front.phase_origin_um if isinstance(front, FdaSpectrum) else front.reference_um
    fine = origin+(mean_peak*front.slope+front.intercept)*factor/mean_peak
    fine = align_period(fine, front.coarse_um, period)
    result = fringe_order_analysis(front.coarse_um, fine, period, config)
    return result.height_um, {"fda_fringe_mode": config.fringe_mode, "height_period_nm": period*1000,
        "fda_average_gap_nm": result.average_gap_um*1000,
        "fda_phase_bias_rad": result.average_gap_um*2*np.pi/period,
        "fda_reference_nm": result.reference_um*1000,
        "fda_connected_gap_nm": result.connected_gap_um*1000,
        "fda_merit_nm": result.merit_um*1000, "fda_model_gap_nm": result.model_gap_um*1000,
        "postprocessing": f"Core FDA FringeOrderAnalysis mode {config.fringe_mode}"}
