"""重心改进版。内部长度单位 μm，间隔 i 对应原帧 i 到 i+1。"""
import numpy as np
from scipy import linalg

from .clock import Clock, _coupled_correction, _departs_from_line, _fit_line, _frame_profile, _height_start, _table
from .islands import _runs
from .joint import _fit_once, observable
from .model import reference_residual


MIN_RUN = 6


def continuous_support(mask):
    """在严格判据的原始帧序上检查连续性，分段检测填过的缺口不计入长度。"""
    keep = np.zeros_like(mask, dtype=bool)
    for start, stop in _runs(mask):
        if stop - start >= MIN_RUN:
            keep[start:stop] = True
    if not keep.any():
        raise ValueError(f"没有连续 {MIN_RUN} 帧的有效条纹，无法联合估计扫描间隔。")
    return keep


def accumulate(steps):
    return np.r_[0., np.cumsum(steps)]


def interval_clock(ref, step, wavelength, width, visible, *, use_arma=False):
    """原帧序列保留所有间隔，仅以有条纹帧的灰度拟合平均步长和逐帧扰动。"""
    n = len(visible)
    ids = np.flatnonzero(visible)
    if len(ids) < 4:
        raise ValueError("有条纹的曝光少于四帧。")
    subset = ref.subset(slice(None), ids)
    t = np.arange(n, dtype=float) - (n-1)/2
    origin, period, fringe = (n-1)*step/2, 2*n*step, wavelength/2
    osc = np.empty(0)
    args = (wavelength, step, period, fringe)
    table = _table(period, step, wavelength, width, 0.)
    height = _height_start(subset, accumulate(np.full(n-1, step))[ids], table, step, fringe)
    slope, width, phase, height, _ = _fit_line(
        subset, t[ids], origin, np.zeros(len(ids)), step, width, 0., height, *args, 10, osc)
    table = _table(period, step, wavelength, width, phase)
    if use_arma:
        from .arma_init import initialize_arma
        return initialize_arma(subset, visible, args, slope, width, phase,
                               height - (origin + t[0]*slope), table)
    dynamic = _departs_from_line(subset, origin + t[ids]*slope, height, table,
                                  np.ones(len(ids), dtype=bool), fringe)[0]
    changes = np.zeros(n-1)
    first = 0.
    used = visible.copy()
    if dynamic:
        for _ in range(5):
            previous = first + accumulate(changes)
            line = origin + t*slope
            residual, ar, sigma, used = _frame_profile(
                subset, line[ids], height, table, fringe, np.ones(len(ids), dtype=bool),
                previous[ids], time_mask=visible)
            offset, height, increment = _coupled_correction(
                subset, line, residual, height, table, fringe, ar, sigma, t, frames=ids)
            first, changes = offset[0], np.diff(offset)
            slope, width, phase, height, _ = _fit_line(
                subset, t[ids], origin, offset[ids], slope+increment, width, phase,
                height, *args, 4, osc)
            table = _table(period, step, wavelength, width, phase)
            if np.max(np.abs(offset-previous)) < 1e-5:
                break
    steps = slope + changes
    position = accumulate(steps)
    z = origin + first + t[0]*slope + position[ids]
    _, gain, _, derivative = reference_residual(subset.raw, z, height, table)
    info = ((gain / subset.noise * derivative)**2).sum(axis=0)
    used[ids] &= info > (12 / fringe)**2
    return Clock(position, width, phase, dynamic, osc, used, steps)


class IntervalModel:
    """只把可估间隔放进法方程。T 的 QR 分解改善长扫描的条件数。"""

    def __init__(self, initial, free, frames):
        self.steps = initial.copy()
        self.ids = np.flatnonzero(free)
        self.frames = frames
        if not self.ids.size:
            raise ValueError("没有可估计的连续间隔。")
        # T[j,i] = 1 表示第 i 个可估间隔在第 j 次观测之前。
        matrix = (frames[:, None] > self.ids).astype(float)
        self.basis, self.r = linalg.qr(matrix, mode="economic", check_finite=False)
        self.uniform = matrix.sum(axis=1)

    def increments(self, move):
        return linalg.solve_triangular(self.r, self.basis.T @ move, check_finite=False)

    def propose(self, increments, scale):
        trial = self.steps.copy()
        trial[self.ids] += scale*increments
        return trial, accumulate(trial)[self.frames]


def fit_intervals(ref, initial, height, q, spectrum, gauge, dynamic, frames, cores, *, adaptive_damping=False):
    """有光区用灰度更新。若间隔失去可观测性，冻结到初始化值并从同一初态重算。"""
    n = len(initial)+1
    free = np.zeros(n-1, dtype=bool)
    for core in cores:
        free[core[:-1][np.diff(core) == 1]] = True
    # 分离波包的常数项只从运动方差中消去，不对各段施加平均位置约束。
    trend = None
    if len(cores) > 1:
        trend = np.column_stack([np.isin(frames, core)/np.sqrt(len(core)) for core in cores])
    passes = 0
    while True:
        passes += 1
        model = IntervalModel(initial, free, frames)
        _, h, spec, fit, info, _ = _fit_once(
            ref, accumulate(model.steps)[frames], height, q, spectrum, gauge, dynamic,
            np.empty(0), frames, model.basis, trend, intervals=model, adaptive_damping=adaptive_damping)
        valid = np.zeros(n, dtype=bool)
        supported = np.zeros(n-1, dtype=bool)
        sd, step_sd = np.full(n, np.nan), np.full(n-1, np.nan)
        for core in cores:
            loc = np.searchsorted(frames, core)
            obs, edges, error, err_step, _ = observable(info[np.ix_(loc, loc)], 2*np.pi/gauge.center)
            valid[core], sd[core] = obs, error
            pair = np.flatnonzero(np.diff(core) == 1)
            supported[core[pair]], step_sd[core[pair]] = edges[pair], err_step[pair]
        if np.all(supported[free]):
            break
        free &= supported
    step_sd[~free] = np.nan
    fit.update(freeIntervals=model.ids, supportPasses=passes,
               stepUpdateNm=1000*(model.steps-initial))
    score = np.full(n, -np.inf)
    score[frames] = np.diag(info)
    score[~valid] = -np.inf
    return (accumulate(model.steps), h, spec, fit, valid, free, sd, step_sd, int(score.argmax()))
