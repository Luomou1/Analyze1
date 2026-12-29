"""ARMA(2,1) 初始化。只把连续强条纹帧对作为步长观测，缺测间隔用条件均值。"""
import numpy as np
from scipy import linalg

from .arma import conditional_map, fit_motion
from .clock import Clock, _departs_from_line, _fit_line, _frame_candidates, _profile_normal, _select_branch, _table
from .intervals import accumulate
from .model import EPS, reference_residual, symmetric


def _select_motion(ref, ids, steps, step, slope, height, table, fringe):
    z = accumulate(steps)
    line = (ids-ids[0])*slope + z[ids[0]]
    candidates = _frame_candidates(ref, line, height, table, fringe,
                                   np.ones(len(ids), bool), z[ids]-line)
    if candidates is None:
        raise ValueError("没有足够的条纹信息估计 ARMA(2,1) 初值。")
    first, centers, loss, variance, strong, floor, _ = candidates
    pairs = np.flatnonzero((np.diff(ids) == 1) & strong[:-1] & strong[1:])
    valid = np.zeros(len(steps), bool)
    valid[ids[pairs]] = True
    rough = np.zeros_like(steps)
    rough[valid] = np.diff(first)[pairs]+slope
    model = fit_motion(1000*rough, valid, 1000*step, 2)
    mapping, precision = conditional_map(model.covariance, valid)
    precision /= max(model.sigma_nm/1000, np.sqrt(2)*floor, np.spacing(fringe))**2

    # 灰度候选量是每帧偏差。用差分矩阵把时间相关性施加在实际相邻的帧间隔上。
    diff = np.eye(len(ids))[pairs+1]-np.eye(len(ids))[pairs]
    weight = diff.T @ precision
    diagonal = np.diag(weight @ diff)
    groups = [np.flatnonzero((diagonal > 0) & (np.arange(len(ids)) % 3 == i)) for i in range(3)]
    offsets = first.copy()
    for _ in range(4):
        for group in groups:
            if not group.size:
                continue
            x = diff @ offsets + (slope-step)
            predicted = offsets[group] - weight[group] @ x / diagonal[group]
            offsets[group] = _select_branch(centers[:, group], loss[:, group], variance[:, group],
                                             predicted, diagonal[group])
    x = diff @ offsets + (slope-step)
    # 累加只用于把间隔代回光学模型，未观测帧不会因此增加灰度残差。
    design = np.vstack([np.zeros((1, len(x))), np.cumsum(mapping, axis=0)])[ids]
    return x, mapping, design, precision, model.coefficients, strong, line + offsets


def _sync_reference_heights(raw, height, selected_z, rebuilt_z):
    """帧间隔重新累加后，保持每个参考块主条纹处的 z - h 不变。"""
    # 缺测间隔两侧的零点偏移可能不同。各块按偏离背景最远的可见帧同步，亮纹和暗纹都可用。
    anchors = np.argmax(np.abs(raw - np.median(raw, axis=1, keepdims=True)), axis=1)
    return height + (rebuilt_z - selected_z)[anchors]


def _refine(ref, nominal, x, design, precision, height, table, fringe):
    """用可见帧的灰度和间隔协方差共同更新步长及参考高度。"""
    for _ in range(5):
        z = nominal + design @ x
        info, score, u, up, ih, residual = _profile_normal(ref, z, height, table)
        normal = symmetric(design.T @ info @ design + precision)
        delta = linalg.solve(normal, design.T @ score-precision @ x, assume_a="pos", check_finite=False)
        motion = design @ delta
        dh = (up*(u*motion-residual)).sum(axis=1)/ih
        alpha = min(1., fringe/(5*max(np.max(abs(motion)), np.max(abs(dh)), EPS)))
        before = np.sum(residual**2) + x @ precision @ x
        for _ in range(8):
            trial = x + alpha*delta
            hh = height + alpha*dh
            rr = reference_residual(ref.raw, nominal + design @ trial, hh, table)[0] / ref.noise
            if np.sum(rr**2) + trial @ precision @ trial <= before:
                x, height = trial, hh
                break
            alpha *= .5
        else:
            break
        if np.max(np.abs(alpha*motion)) < 1e-6:
            break
    return x, height


def initialize_arma(ref, visible, args, slope, width, phase, height, table):
    """用于单个波包和全帧的同一初始化。所有距离为 μm，统计计算用 nm。"""
    wavelength, step, period, fringe = args
    ids = np.flatnonzero(visible)
    n = len(visible)
    oscillator = np.empty(0)
    dynamic = _departs_from_line(ref, ids*slope, height, table, np.ones(len(ids), bool), fringe)[0]
    steps = np.full(n-1, slope)
    used = visible.copy()
    if dynamic:
        nominal = ids*step
        for _ in range(5):
            previous = accumulate(steps)
            x, mapping, design, precision, coefficients, strong, selected_z = _select_motion(
                ref, ids, steps, step, slope, height, table, fringe)
            used[ids] = strong
            height = _sync_reference_heights(ref.raw, height, selected_z, nominal + design @ x)
            x, height = _refine(ref, nominal, x, design, precision, height, table, fringe)
            # 调整公共步长时，缺失间隔随同一条件预测关系变化。
            direction = design.sum(axis=1)
            t = direction-direction.mean()
            z = nominal + design @ x
            scale, width, phase, height, _ = _fit_line(
                ref, t, 0., z-step*t, step, width, phase, height, *args, 4, oscillator)
            x = x + (scale-step)
            height = height + (scale-step)*direction.mean()
            steps = step + mapping @ x
            table = _table(period, step, wavelength, width, phase)
            if np.max(np.abs(accumulate(steps)-previous)) < 1e-5:
                break
    else:
        valid = visible[:-1] & visible[1:]
        model = fit_motion(steps*1000, valid, step*1000, 2)
        coefficients = model.coefficients
        mapping, _ = conditional_map(model.covariance, valid)
        steps[~valid] = step + mapping[~valid] @ (steps[valid]-step)
    z = accumulate(steps)
    _, gain, _, derivative = reference_residual(ref.raw, z[ids], height, table)
    info = ((gain / ref.noise * derivative)**2).sum(axis=0)
    used[ids] &= info > (12/fringe)**2
    return Clock(z, width, phase, dynamic, oscillator, used, steps, arma=coefficients)
