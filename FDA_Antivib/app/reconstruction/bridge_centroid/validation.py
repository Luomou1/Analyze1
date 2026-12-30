"""重建完成后独立做参考块留出对照，结果不回写正式轨迹、频谱或高度。"""

import numpy as np
from scipy.spatial import cKDTree

from .clock import optical_clock
from .joint import _fit_once, joint_fit
from .model import (TAU, amplitude, center_rows, fringe_field, initial_bandwidth,
                    photon_support, whole_height)


def reference_split(coordinates):
    """按采样顺序等距留出约 1/5，排除与留出块有像素重叠的训练块。"""
    held = np.arange(2, len(coordinates), 5)
    if not len(held):
        return np.arange(len(coordinates)), held
    distance, _ = cKDTree(coordinates[held]).query(coordinates, p=np.inf)
    # sample_references 的局部区域半径至多为 2，两中心切比雪夫距离须超过 4。
    return np.flatnonzero(distance > 4), held


def reference_errors(raw, z, height, q, spectrum):
    """消除每块的常量背景和非负增益后，按原始灰度计数计算 RMS。"""
    wave = fringe_field(z, height, q, spectrum)
    ac = center_rows(raw)
    residual = ac - np.maximum(0, amplitude(wave, ac)) * wave
    return np.sqrt(np.mean(residual**2, axis=1))


def compare_references(ref, observed, step, k0, bridged, *, interval_init=None, adaptive_damping=False):
    if bridged or np.any(np.diff(np.flatnonzero(observed)) > 1):
        return {"reason": "分离条纹段不跨暗区做统一步长对照"}
    train, held = reference_split(ref.coordinates)
    if len(train) < 16 or not len(held):
        return {"reason": "没有足够的不重叠参考块"}
    try:
        return _refit(ref.subset(train), ref.subset(held), observed, step, k0, interval_init,
                      adaptive_damping=adaptive_damping)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        # 诊断不可辨识时保留已完成的正式重建，并明确告知缺失原因。
        return {"reason": f"留出对照未完成，{exc}"}


def _refit(training, held, observed, step, k0, interval_init, *, adaptive_damping=False):
    from . import _spectrum_start

    # 共享输入 K0 与有效帧范围，不借用全样本的最终频谱、轨迹或参考高度。
    visible = photon_support(training) & observed
    frames = np.flatnonzero(visible)
    if len(frames) < 4 or np.any(np.diff(frames) != 1):
        return {"reason": "训练块未形成连续有效条纹段"}
    wavelength = TAU / k0
    width = initial_bandwidth(training.raw, step, wavelength)
    if interval_init is not None:
        from .intervals import fit_intervals
        clock = interval_init(training, step, wavelength, width, visible)
    else:
        clock = optical_clock(training, step, wavelength, width, visible)
    q, seed, gauge = _spectrum_start(training, step, 2*k0, wavelength,
                                     clock.width, clock.phase, False)
    linear = np.polyval(np.polyfit(frames, clock.position[frames], 1), frames)
    starts = (frames * step, linear, clock.position[frames])
    train = training.subset(slice(None), frames)
    raw = held.raw[:, frames]
    heights = [whole_height(train.raw, z, q, seed) for z in starts]
    valid = np.isfinite(heights).all(axis=0)
    if valid.sum() < 8:
        return {"reason": "三种轨迹共同可拟合的训练块不足"}
    train = train.subset(valid)
    rms, converged, slopes = [], [], []
    for i, (z, h) in enumerate(zip(starts, heights, strict=True)):
        # 三组均重估公共谱和训练块高度，区别仅在允许的轨迹自由度。
        if i == 0:
            fit = _fit_once(train, z, h[valid], q, seed.copy(), gauge, False, np.empty(0),
                            frames, None, None, fixed_positions=True, adaptive_damping=adaptive_damping)
        elif interval_init is not None:
            # 两个对照均保留原帧号。统一步长仅开放一个增量，逐帧模型开放所有有效间隔。
            initial = clock.intervals.copy()
            if i == 1:
                initial[frames[:-1]] = np.diff(linear)
            shifted_h = h[valid] + initial[:frames[0]].sum() - z[0]
            full, hh, spec, stats, *_ = fit_intervals(
                train, initial, shifted_h, q, seed.copy(), gauge, i == 2, frames, [frames],
                adaptive_damping=adaptive_damping)
            fit = (full[frames], hh, spec, stats)
        else:
            fit = joint_fit(train, z, h[valid], q, seed.copy(), gauge, i == 2,
                            clock.oscillator if i == 2 else np.empty(0), frames)
        positions, _, spectrum, history = fit[:4]
        converged.append(history["converged"])
        slopes.append(float(np.polyfit(frames, positions, 1)[0]*1000))
        # 留出块只用来估它自己的高度、背景与增益，不能反馈给公共模型。
        local = whole_height(raw, positions, q, spectrum)
        rms.append(reference_errors(raw, positions, local, q, spectrum))
    keep = np.isfinite(rms).all(axis=0)
    if not keep.any():
        return {"reason": "三种轨迹没有共同有效的留出块"}
    return dict(rms=np.asarray(rms)[:, keep], coordinates=held.coordinates[keep]+1,
                trainCount=int(valid.sum()), heldCount=len(held.raw), frames=frames+1,
                slopesNm=slopes, converged=converged)
