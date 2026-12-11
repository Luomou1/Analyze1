"""代表像素交替模型/公共帧相位求解，保留无观测帧的标识。"""

from dataclasses import dataclass

import numpy as np
from app.reconstruction.metro.origin_model_math import fit_linear, residual_correction
from app.reconstruction.metro.origin_model_motion import frame_error, finish_coordinates
from app.reconstruction.metro.origin_model_initial import (
    BUFFER_LENGTH, NOMINAL_INCREMENT, intensity_state, model_length, spectrum_width, valid_frames,
)
from app.reconstruction.metro.origin_model_solver import native_clamp, solve_equations
from app.reconstruction.metro.spectral import Progress
from app.reconstruction.metro.config import AnalysisConfig
from app.reconstruction.metro.errors import ErrorCode, MetroError
from app.reconstruction.metro.types import FloatArray


@dataclass(frozen=True, slots=True)
class ModelScan:
    time: FloatArray
    sigma: float
    quadratic: float
    cubic: float
    confidence: FloatArray
    counts: FloatArray
    history: FloatArray
    residual: FloatArray
    average: float
    length: int
    valid_frames: np.ndarray
    nominal_increment: float


def sample_indices(peaks: np.ndarray, frames: int, length: int) -> np.ndarray:
    if length == frames:
        return np.broadcast_to(np.arange(frames), (len(peaks), frames))
    return peaks[:, None]-length//2+np.arange(length)


def initial_width(signals: FloatArray, delta: float) -> float:
    """DBFD0/DB770；保留旧调用签名，宽度公式不使用名义增量替换64常量。"""
    return spectrum_width(signals)


def representative_weights(peaks: np.ndarray, frames: np.ndarray, length: int) -> FloatArray:
    """49DE0只裁掉无效端点，内部无效帧仍在半开拟合区间内。"""
    half = length//2
    result = np.zeros((len(peaks), BUFFER_LENGTH))
    for row, peak in enumerate(peaks):
        offset = peak-BUFFER_LENGTH//2
        left, right = max(0, BUFFER_LENGTH//2-half), min(BUFFER_LENGTH-1, BUFFER_LENGTH//2+half)
        while left < right and not frames[offset+left]:
            left += 1
        while left <= right-1 and not frames[offset+right-1]:
            right -= 1
        if right-left >= 4:
            result[row, left:right] = 1.
    return result


def amplitude_adjustment(amplitude: FloatArray, background: FloatArray, phase: FloatArray,
                         contribution: np.ndarray, frames: np.ndarray,
                         confidence: FloatArray) -> FloatArray:
    """D8EE0：帧支持不足时清除原厂帧标记/置信；修正没有本机开关。"""
    ratio = amplitude/background
    design = np.column_stack((np.ones(len(phase)), np.cos(2*phase), np.sin(2*phase)))
    total = np.zeros(len(phase)); counts = np.zeros(len(phase))
    for frame in np.flatnonzero(frames):
        rows = np.flatnonzero(contribution[:, frame])
        if len(rows) < 4 or rows[-1]-rows[0] <= 1:
            frames[frame] = False; confidence[frame] = 0.
            continue
        selected = design[rows]
        coefficients, _ = solve_equations((selected.T@selected)[None], (selected.T@ratio[rows])[None])
        coefficients = coefficients[0]
        total[rows] += selected@coefficients/coefficients[0]
        counts[rows] += 1
    scale = np.ones(len(phase))
    np.divide(total, counts, out=scale, where=counts > 0)
    exponent = np.minimum(1., .04*np.mean(confidence[frames]))
    return amplitude/native_clamp(np.abs(scale), .9, 1.1)**exponent


def estimate_motion(signals: FloatArray, peaks: np.ndarray, length: int,
                    config: AnalysisConfig, progress: Progress | None,
                    common_k0: float | None = None) -> ModelScan:
    frames = signals.shape[1]
    # 有公共频谱载频时按high2g的实测K0换算每帧相位；缺省仍保留原厂构造器π/2。
    delta = 2*common_k0*config.step_um if common_k0 is not None else NOMINAL_INCREMENT
    indices = sample_indices(peaks, frames, BUFFER_LENGTH)
    window = np.take_along_axis(signals, indices, axis=1)
    sigma = initial_width(window, delta)
    length = model_length(sigma, delta)
    if length >= BUFFER_LENGTH:
        raise MetroError(ErrorCode.MOTION, "原厂模型窗口不小于64点提取缓冲，无法建立ModelFit模型。")
    frame_valid = valid_frames(peaks, frames, length)
    if not frame_valid.any():
        raise MetroError(ErrorCode.MOTION, "没有通过原厂峰数和峰帧跨度检查的模型有效帧。")
    nominal = (np.arange(frames)+1)*delta
    time = nominal.copy()
    # DE6A0将外层+2B8复制到calculator+B0，覆盖DBD60默认10%。
    state = intensity_state(window, threshold=2*config.maximum*config.modulation_percent/100)
    eta, pixel_valid = state.offset.copy(), state.valid.copy()
    quadratic = cubic = 0.
    history: list[list[float]] = []
    confidence = frame_valid.astype(float)
    spread = confidence.copy()
    frame_axis = np.arange(frames)
    coverage = (frame_axis[None, :]-peaks[:, None] >= -length//2)
    coverage &= frame_axis[None, :]-peaks[:, None] < length//2
    for iteration in range(11):
        if progress:
            progress(20+int(45*iteration/11), f"originmodelfit模型迭代 {iteration+1}")
        time -= np.mean(time[frame_valid])  # D8D20在本轮开始居中。
        rho = time.copy()
        center = .5*(time[peaks-1]+time[peaks])+eta
        sample_weight = representative_weights(peaks, frame_valid, length)
        sample_weight[~pixel_valid] = 0.
        fitted = fit_linear(window, time[indices], center, np.full(len(signals), sigma),
                            quadratic, cubic, sample_weight)
        pixel_valid &= fitted.valid
        accepted = pixel_valid
        correction = residual_correction(window, time[indices], fitted, quadratic, cubic, sample_weight)
        if not accepted.any():
            raise MetroError(ErrorCode.MOTION, "原厂四列拟合未保留可用代表像素，公共模型无法建立。")
        weights = np.where(accepted, fitted.amplitude, 0.)
        weight_sum = weights.sum()
        correction[~accepted] = 0.
        old_sigma = sigma
        eta[accepted] += native_clamp(correction[accepted, 0], -2*np.pi, 2*np.pi)
        sigma = float(np.sum(weights*(old_sigma+correction[:, 1]))/weight_sum)
        quadratic += float(np.sum(weights*correction[:, 3])/weight_sum)
        cubic += float(np.sum(weights*correction[:, 4])/weight_sum)
        local_x = time[indices]-center[:, None]
        envelope = np.exp(-.5*(local_x/old_sigma)**2)*sample_weight
        sums = np.zeros(frames); slope_sum = sums.copy()
        np.add.at(sums, indices.ravel(), envelope.ravel())
        np.add.at(slope_sum, indices.ravel(), (envelope*correction[:, 2, None]).ravel())
        local_slope = np.divide(slope_sum, sums+1e-9, out=np.zeros(frames), where=sums != 0)
        prefix = np.cumsum(local_slope)
        averaged = np.r_[prefix[0], (prefix[:-1]+prefix[1:])/2]
        averaged -= averaged[frame_valid].mean()
        time[frame_valid] += delta*averaged[frame_valid]*(1-iteration/9)
        factor = .54*np.mean(spread[frame_valid])
        if factor < 1.:  # DAD80默认模型开关开启；不同于固定参数截断。
            quadratic *= factor; cubic *= factor
        contribution = coverage & accepted[:, None] & frame_valid[None, :]
        amplitude = amplitude_adjustment(fitted.amplitude, fitted.background, fitted.phase,
                                         contribution, frame_valid, confidence)
        if not frame_valid.any():
            raise MetroError(ErrorCode.MOTION, "原厂幅值修正阶段没有保留可用模型帧。")
        time -= np.mean(time[frame_valid])
        eta[accepted] = native_clamp(eta[accepted], -length//2*delta, length//2*delta)
        center = .5*(time[peaks-1]+time[peaks])+eta
        x = time[None, :]-center[:, None]
        g = np.exp(-.5*(x/sigma)**2)
        angle = rho[None, :]+fitted.phase[:, None]+quadratic*x**2+cubic*x**3
        contribution &= frame_valid[None, :]
        cosine = amplitude[:, None]*g*np.cos(angle)
        sine = amplitude[:, None]*g*np.sin(angle)
        target = signals-fitted.background[:, None]-fitted.trend[:, None]*time
        last = frame_error(cosine, sine, target, contribution)
        observed = last.valid & frame_valid
        confidence[observed] = last.confidence[observed]
        for frame in np.flatnonzero(observed):
            spread[frame] = np.std(center[contribution[:, frame]])
        updated = time+last.error_rad
        residual = np.unwrap(updated-nominal)
        updated = nominal+residual
        updated[0] = time[0]  # DAD80从第二帧开始回写。
        change = float(np.max(np.abs(updated[1:]-time[1:])))
        history.append([iteration+1, change, float(np.mean(last.residual[observed]))])
        time = updated
        if change < .002:
            break
    cumulative, average, trust = finish_coordinates(time, frame_valid, confidence)
    return ModelScan(cumulative, sigma, quadratic, cubic, trust,
                     last.counts.astype(float), np.asarray(history), last.residual,
                     average, length, frame_valid.copy(), delta)
