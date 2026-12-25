"""识别分离的条纹包，并在每段内部初始化扫描轨迹。"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .clock import optical_clock
from .model import EPS, TINY


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return edges.reshape(-1, 2)


def _envelope_splits(env, strong, segment, sigma):
    peak_idx = env[:, segment].argmax(axis=1)
    peak = env[np.arange(env.shape[0]), segment[peak_idx]]
    peak_at = segment[peak_idx]
    valid = (peak > 6 * sigma) & (env.max(axis=1) <= 1.25 * peak)
    if valid.sum() < 16:
        return None, np.inf
    sorted_peaks = np.sort(peak_at[valid])
    distances = np.diff(sorted_peaks)
    gap = distances.argmax()
    if distances[gap] < 15:
        return None, np.inf
    cut = (sorted_peaks[gap] + sorted_peaks[gap+1]) * .5
    left, right = valid & (peak_at <= cut), valid & (peak_at > cut)
    nl, nr = left.sum(), right.sum()
    if min(nl, nr) < 8:
        return None, np.inf
    cl, cr = strong[left][:, segment].sum(axis=0), strong[right][:, segment].sum(axis=0)
    shared = int(np.sum((cl >= max(4, int(.15 * nl))) & (cr >= max(4, int(.15 * nr)))))
    if shared > 2:
        return None, shared
    between = (segment >= np.ceil(np.median(peak_at[left]))) & (segment <= np.floor(np.median(peak_at[right])))
    if np.any(between):
        fl, fr = cl[between] / nl, cr[between] / nr
        cut = segment[between][np.argmin(np.abs(fl - fr) + .25 * (fl + fr))]
    cut = int(np.floor(cut))
    left_segment, right_segment = segment[segment <= cut], segment[segment > cut]
    if min(len(left_segment), len(right_segment)) >= 6:
        return (left_segment, right_segment), shared
    return None, shared


def detect_islands(ref, visible, *, counts=None):
    """暗区、切口像素重叠及双峰弱连接依次判断两个波包是否连通。"""
    env = ref.envelope()
    minimum = max(6, int(.02 * len(env)))
    strong = (env > 6 * ref.noise) & (env > .08 * env.max(axis=1, keepdims=True))
    qualifying = strong.sum(axis=0)
    if counts is not None:
        counts["count"] = qualifying
    strict = (qualifying >= minimum) & visible
    closed = np.convolve(np.convolve(strict, np.ones(3), mode="same") > 0,
                         np.ones(3), mode="same") == 3
    base = []
    for start, stop in _runs(closed):
        if stop - start >= 6:
            if base and start - base[-1][1] < 4:
                base[-1] = (base[-1][0], stop)
            else:
                base.append((start, stop))
    reason = "dark_gap" if len(base) >= 2 else "single_connected"
    queue = deque()
    for start, stop in base:
        boundaries = [start]
        for cut in range(start + 5, stop - 6):
            left = strong[:, max(start, cut - 2):cut + 1].any(axis=1)
            right = strong[:, cut + 1:min(stop, cut + 4)].any(axis=1)
            if (left & right).sum() < minimum:
                boundaries.append(cut + 1)
        if len(boundaries) > 1 and reason == "single_connected":
            reason = "pixel_bridge_cut"
        boundaries.append(stop)
        queue.extend(np.arange(lo, hi) for lo, hi in zip(boundaries[:-1], boundaries[1:]) if hi - lo >= 6)

    result, min_neck = [], np.inf
    while queue:
        segment = queue.popleft()
        if len(segment) >= 16:
            split, shared = _envelope_splits(env, strong, segment, ref.noise[:, 0])
            min_neck = min(min_neck, shared)
            if split is not None:
                if reason == "single_connected":
                    reason = "weak_neck_overlap"
                queue.extendleft(reversed(split))
                continue
        result.append(segment)
    result.sort(key=lambda segment: segment[0])
    return result, strict, closed, reason, min_neck


def _robust_line(time, z, fringe):
    middle = np.median(time)
    centered = time - middle
    slope = np.median(np.diff(z) / np.maximum(np.diff(time), 1))
    offset = np.median(z - slope * centered)
    design = np.column_stack((np.ones_like(centered), centered))
    for _ in range(6):
        residual = z - (offset + slope * centered)
        sigma = max(1.4826 * np.median(np.abs(residual - np.median(residual))), fringe / 40, 1e-4)
        weight = np.minimum(1, 1.345 * sigma / np.maximum(np.abs(residual), TINY))
        offset, slope = linalg.solve(design.T @ (weight[:, None] * design), design.T @ (weight * z),
                                     assume_a="pos", check_finite=False)
    return offset - slope * middle, slope


@dataclass
class IntervalCores:
    cores: list
    pixel_groups: list
    active_frames: np.ndarray
    width: float
    phase: float
    dynamic: bool


@dataclass
class Bridge:
    cores: list
    pixel_groups: list
    active_frames: np.ndarray
    basis: np.ndarray
    constraint: np.ndarray
    position: np.ndarray
    width: float
    phase: float
    dynamic: bool
    slipped_frames: np.ndarray
    within_step: float
    within_step_se: float


def bridge_clock(ref, raw_islands, strict, closed, step, wavelength, width, *, intervals=False):
    n = ref.raw.shape[1]
    fringe = wavelength / 2
    excess = np.maximum(ref.envelope()**2 - 4 * ref.variance[:, None], 0)
    energy = np.column_stack([excess[:, segment].sum(axis=1) for segment in raw_islands])
    best = energy.argmax(axis=1)
    total = energy.sum(axis=1)
    best[(total <= 0) | (energy.max(axis=1) < .75 * total)] = -1
    cores, core_z, groups, widths, phases, slipped = [], [], [], [], [], []
    dynamic = False
    for i, segment in enumerate(raw_islands):
        pixels = np.flatnonzero(best == i)
        if len(pixels) < 8:
            continue
        lo = (raw_islands[i-1][-1] + segment[0]) // 2 + 1 if i > 0 else 0
        hi = (segment[-1] + raw_islands[i+1][0]) // 2 if i+1 < len(raw_islands) else n-1
        window = np.arange(max(0, segment[0] - 8), min(n, segment[-1] + 9))
        owned = (window >= lo) & (window <= hi)
        can_fit = (strict if intervals else closed)[window] & owned
        if len(window) < 16 or can_fit.sum() < 6:
            continue
        try:
            if intervals:
                from .intervals import interval_clock
                local = interval_clock(ref.subset(pixels, window), step, wavelength, width, can_fit)
            else:
                local = optical_clock(ref.subset(pixels, window), step, wavelength, width, can_fit)
        except ValueError as error:
            if str(error) != "光谱超出可采样频带。":
                raise
            continue
        core = strict[window] & owned & local.observed
        if core.sum() < 6:
            core = strict[window] & owned
        if core.sum() < 6:
            continue
        core_idx = np.flatnonzero(core)
        intercept, slope = _robust_line(window[core_idx], local.position[core_idx], fringe)
        error = local.position[core_idx] - (intercept + slope * window[core_idx])
        median = np.median(error)
        mad = max(1.4826 * np.median(np.abs(error - median)), .005)
        keep = np.abs(error - median) <= max(4.5 * mad, .35 * fringe)
        slipped.extend(window[core_idx[~keep]])
        mask = np.zeros(len(window), dtype=bool)
        mask[core_idx[keep]] = True
        runs = _runs(mask)
        if not len(runs):
            continue
        start, stop = runs[np.argmax(runs[:, 1] - runs[:, 0])]
        if stop - start >= 6:
            cores.append(window[start:stop])
            core_z.append(local.position[start:stop])
            groups.append(pixels)
            widths.append(local.width)
            phases.append(local.phase)
            dynamic |= local.dynamic or bool(len(local.oscillator))

    if len(cores) < 2:
        return None
    if intervals:
        # 局部筛选仅选参考块和谱初值。段间距由全帧初始间隔决定。
        return IntervalCores(cores, groups, np.sort(np.concatenate(cores)), float(np.median(widths)),
                             float(np.angle(np.exp(1j*np.asarray(phases)).sum())), dynamic)
    # 名义步长锁住各段均值，段内仍由灰度数据修正。
    active = np.concatenate(cores)
    arrangement = np.argsort(active)
    constraint = linalg.block_diag(*(np.ones((len(core), 1)) / np.sqrt(len(core)) for core in cores))
    constraint = constraint[arrangement, :]
    basis = linalg.null_space(constraint.T)
    if not basis.size:
        raise ValueError("孤岛桥接约束后缺少可更新自由度。")
    tc = np.concatenate([core - core.mean() for core in cores])
    zc = np.concatenate([z - z.mean() for z in core_z])
    within = tc @ zc / max(tc @ tc, TINY)
    within_se = np.sqrt(np.sum((zc - within * tc)**2) / max(1, len(tc) - len(cores) - 1) / max(tc @ tc, TINY))
    z = step * np.arange(n, dtype=float)
    for core, local in zip(cores, core_z, strict=True):
        z[core] = local - (local - z[core]).mean()
    return Bridge(cores, groups, active[arrangement], basis, constraint, z, float(np.median(widths)),
                  float(np.angle(np.exp(1j * np.asarray(phases)).sum())), dynamic, np.sort(slipped),
                  within, within_se)
