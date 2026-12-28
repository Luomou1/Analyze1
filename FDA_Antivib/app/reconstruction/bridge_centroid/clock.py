"""用模板、相位分支及原灰度初始化扫描轨迹。"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

from .model import (
    EPS, TAU, TINY, ReferenceTable, center_rows, nuisance, optical_spectrum,
    pinv_absolute, reference_residual, refine_references, row_square, row_unit, symmetric,
)


@dataclass
class Clock:
    position: np.ndarray
    width: float
    phase: float
    dynamic: bool
    oscillator: np.ndarray
    observed: np.ndarray
    intervals: np.ndarray | None = None
    arma: tuple[float, ...] | None = None


def _table(period, step, wavelength, width, phase):
    q, spectrum = optical_spectrum(period, step, wavelength, width, phase)
    return ReferenceTable(q, spectrum, period)


def _oscillation(t, osc):
    if not len(osc):
        return np.zeros_like(t)
    return osc[0] * np.cos(osc[2] * t) + osc[1] * np.sin(osc[2] * t)


def _height_start(ref, z, table, step, fringe):
    delta = min(step / 2, fringe / 12)
    grid = np.linspace(z[0], z[-1], int(np.ceil((z[-1] - z[0]) / delta)) + 1)
    template = row_unit(center_rows(table.at(z - grid[:, None])))
    ids = (center_rows(ref.raw) @ template.T).argmax(axis=1)
    return refine_references(ref.raw, z, grid[ids], table, 4)


def _departs_from_line(ref, z, h, table, visible, fringe):
    res, amp, _, derivative = reference_residual(ref.raw, z, h, table)
    direction = (amp / ref.noise) * derivative
    information = (direction**2).sum(axis=0)
    contributions = (res / ref.noise) * direction
    score = contributions.sum(axis=0)
    support = visible & (information > (12 / fringe)**2)
    count = int(support.sum())
    variance = (center_rows(contributions.T)**2).sum(axis=1) * len(ref.raw) / max(1, len(ref.raw) - 1)
    individual = score[support]**2 / np.maximum(variance[support], information[support])
    limit = count + 2 * np.sqrt(count * np.log(100)) + 2 * np.log(100)
    dynamic = (count >= 4 and individual.sum() > limit and individual.max() > 2 * np.log(max(2, count) / .01))
    return dynamic, score, information, support


def _periodic_start(t, score, information, support):
    if support.sum() < 9:
        return np.empty(0), 0.
    good = information[support]
    t_support = t[support]
    weight = np.sqrt(good / good.max())
    q, _ = linalg.qr(weight[:, None] * np.column_stack((np.ones_like(t_support), t_support)),
                     mode="economic", check_finite=False)
    target = weight * score[support] / good
    target -= q @ (q.T @ target)
    best, proposal = np.inf, np.empty(0)
    for omega in TAU * np.arange(4, 2 * t.size) / (4 * t.size):
        design = weight[:, None] * np.column_stack((np.cos(omega * t_support), np.sin(omega * t_support)))
        design -= q @ (q.T @ design)
        normal = design.T @ design
        if np.linalg.cond(normal, 1) > 1e8:
            continue
        coef = linalg.solve(normal, design.T @ target, assume_a="pos", check_finite=False)
        loss = float(np.sum((target - design @ coef)**2))
        if loss < best:
            best, proposal = loss, np.r_[coef, omega]
    effective = weight.dot(weight)**2 / np.sum(weight**4)
    return (proposal if effective > 4 else np.empty(0)), effective


def _fit_line(ref, t, origin, deviation, slope, width, phase, height,
              wavelength, step, period, fringe, limit, osc):
    half_span = np.max(np.abs(t))
    scaled_t = t / half_span
    noise = ref.noise
    for _ in range(limit):
        z = origin + t * slope + deviation + _oscillation(t, osc)
        q, source, dsource = optical_spectrum(period, step, wavelength, width, phase, derivative=True)
        table = ReferenceTable(q, source, period)
        height = refine_references(ref.raw, z, height, table, 2)
        residual, gain, wave, derivative = reference_residual(ref.raw, z, height, table)
        residual /= noise
        u = (gain / noise) * derivative
        unit = row_unit(center_rows(wave))
        dh_direction = -nuisance(u, unit)
        hnorm = np.maximum(row_square(dh_direction), TINY)
        hu = dh_direction / np.sqrt(hnorm)[:, None]
        optical_path = z - height[:, None]
        phase_direction = ReferenceTable(q, 1j * source, period).at(optical_path)
        width_direction = ReferenceTable(q, dsource, period).at(optical_path)
        derivatives = [nuisance(u * scaled_t, unit), nuisance((gain / noise) * phase_direction, unit),
                       nuisance((gain / noise) * width_direction, unit)]
        if len(osc):
            cos, sin = np.cos(osc[2] * t), np.sin(osc[2] * t)
            derivatives.extend(nuisance(u * direction, unit) for direction in
                               (cos, sin, t * (-osc[0] * sin + osc[1] * cos)))
        columns = [field - np.einsum("ij,ij->i", field, hu)[:, None] * hu for field in derivatives]
        design = np.column_stack([field.ravel(order="F") for field in columns])
        scale = np.maximum(np.linalg.norm(design, axis=0), EPS)
        design /= scale
        change = (pinv_absolute(design.T @ design, 1e-9) @
                  (design.T @ residual.ravel(order="F"))) / scale
        alpha = min(1., fringe / (4 * max(abs(change[0]), EPS)),
                    (np.pi / 3) / max(abs(change[1]), EPS), np.log(1.5) / max(abs(change[2]), EPS))
        if len(osc):
            alpha = min(alpha, fringe / (4 * max(np.linalg.norm(change[3:5]), EPS)),
                        (np.pi / 3) / max(abs(change[5]) * half_span, EPS))
        height_residual = residual.copy()
        for field, amount in zip(derivatives, change, strict=True):
            height_residual -= field * amount
        dh = np.clip(np.einsum("ij,ij->i", dh_direction, height_residual) / hnorm, -fringe / 4, fringe / 4)
        loss = np.sum(residual**2)
        for _ in range(9):
            new_slope = slope + alpha * change[0] / half_span
            new_phase, new_width = phase + alpha * change[1], width * np.exp(alpha * change[2])
            new_osc = osc + alpha * change[3:] if len(osc) else osc
            if new_slope > 0 and (not len(new_osc) or 0 < new_osc[2] < np.pi):
                trial = _table(period, step, wavelength, new_width, new_phase)
                new_z = origin + t * new_slope + deviation + _oscillation(t, new_osc)
                new_h = refine_references(ref.raw, new_z, height + alpha * dh, trial, 2)
                new_residual = reference_residual(ref.raw, new_z, new_h, trial)[0] / noise
                if np.sum(new_residual**2) <= loss:
                    slope, phase, width, height, osc = new_slope, new_phase, new_width, new_h, new_osc
                    break
            alpha *= .5
        else:
            break
        if np.max(np.abs(alpha * change)) < 1e-6:
            break
    return slope, width, phase, height, osc


def _continuous_branches(cost, grid, offset, line, height, table, amp, raw):
    previous = np.vstack((np.full(cost.shape[1], np.inf), cost[:-1]))
    after = np.vstack((cost[1:], np.full(cost.shape[1], np.inf)))
    minima = (cost < previous) & (cost <= after)
    ranks = np.cumsum(minima, axis=0) - 1
    row, col = np.nonzero(minima)
    shape = int(minima.sum(axis=0).max()), cost.shape[1]
    origin = np.full(shape, np.nan)
    origin[ranks[row, col], col] = grid[row] + offset[col]
    centers, loss, variance = np.zeros(shape), np.full(shape, np.inf), np.ones(shape)
    spacing = grid[1] - grid[0]
    for branch, row_origin in enumerate(origin):
        indices = np.flatnonzero(np.isfinite(row_origin))
        start = row_origin[indices]
        x = start.copy()
        nominal = line[indices] - height[:, None]
        reading = raw[:, indices]
        for _ in range(5):
            wave, derivative = table.at(nominal + x, derivative=True)
            u = amp * derivative
            res = reading - amp * wave
            move = (u * res).sum(axis=0) / np.maximum((u**2).sum(axis=0), TINY)
            next_x = np.clip(x + move, start - spacing, start + spacing)
            change = np.max(np.abs(next_x - x))
            x = next_x
            if change < 1e-8:
                break
        wave, derivative = table.at(nominal + x, derivative=True)
        centers[branch, indices] = x
        loss[branch, indices] = ((reading - amp * wave)**2).sum(axis=0)
        variance[branch, indices] = 1 / np.maximum(((amp * derivative)**2).sum(axis=0), TINY)
    best = loss.min(axis=0)
    dispersion = np.maximum(1, best / max(1, len(raw) - 1))
    return centers, (loss - best) / dispersion, variance * dispersion


def _select_branch(centers, loss, variance, prior, precision):
    objective = loss + (centers - prior)**2 / (variance + 1 / precision)
    win, col = objective.argmin(axis=0), np.arange(centers.shape[1])
    x, v = centers[win, col], variance[win, col]
    return prior + (x - prior) / (1 + v * precision)


def _ar_factor(n, ar):
    return np.eye(n) - ar[0] * np.eye(n, k=-1) - ar[1] * np.eye(n, k=-2)


def _frame_candidates(ref, line, height, table, fringe, visible, offset):
    """提取灰度支持的逐帧相位分支，运动模型在调用方选取。"""
    residual, amp, wave, slope = reference_residual(ref.raw, line + offset, height, table)
    baseline = (ref.raw - amp * wave).mean(axis=1, keepdims=True)
    weighted_amp = amp / ref.noise
    raw = (ref.raw - baseline) / ref.noise
    information = ((weighted_amp * slope)**2).sum(axis=0)
    strong = visible & (information > (12 / fringe)**2)
    if not np.any(strong):
        return None
    weighted_residual = residual / ref.noise
    score = ((weighted_amp * slope) * weighted_residual).sum(axis=0)
    sample = offset[strong] + score[strong] / information[strong]
    noise_floor = np.median(1 / np.sqrt(information[strong]))
    sigma0 = max(1.4826 * np.median(np.abs(sample - np.median(sample))), noise_floor, np.spacing(fringe))
    n = len(line)
    grid = np.arange(-40, 41) * fringe / 80
    origin = line + offset - height[:, None]
    cost = np.array([((raw - weighted_amp * table.at(origin + delta))**2).sum(axis=0) for delta in grid])
    centers, loss, variance = _continuous_branches(cost, grid, offset, line, height, table, weighted_amp, raw)

    # 剩余共同失配相关时，降低由重复观测造成的支路置信度。
    misfit = weighted_residual - (weighted_amp * slope) * (score / np.maximum(information, EPS))
    normalized = row_unit(center_rows(ref.raw))
    gram = normalized.T @ normalized
    effective = np.trace(gram)**2 / max(np.sum(gram**2), EPS)
    temperature = np.maximum(1, (misfit**2).sum(axis=0) / len(normalized)) * len(normalized) / effective
    loss, variance = loss / temperature, variance * temperature
    a, b = weighted_amp * wave, weighted_amp * slope * (fringe / TAU)
    aa, bb, ab = (a*a).sum(axis=0), (b*b).sum(axis=0), (a*b).sum(axis=0)
    diversity = np.maximum(0, 4 * (aa * bb - ab**2) / np.maximum((aa + bb)**2, TINY))
    first = _select_branch(centers, loss, variance, offset * diversity, np.full(n, 1/sigma0**2))
    return first, centers, loss, variance, strong, noise_floor, sigma0


def _frame_profile(ref, line, height, table, fringe, visible, offset, *, time_mask=None):
    candidates = _frame_candidates(ref, line, height, table, fringe, visible, offset)
    if candidates is None:
        mask = visible if time_mask is None else time_mask
        return np.zeros(len(mask)), np.zeros(2), 0., np.zeros_like(mask)
    first, centers, loss, variance, strong, noise_floor, sigma0 = candidates
    n = len(line)
    if time_mask is not None:
        # 条纹拟合只读有效曝光，AR(2) 仍按真实帧序计时。暗区方差无穷大，
        # 因而支路选择只保留运动预测，也不会把缺口两侧误当成连续三帧。
        n = len(time_mask)
        full_strong = np.zeros(n, dtype=bool)
        full_strong[time_mask] = strong
        full_first = np.zeros(n)
        full_first[time_mask] = first
        first, strong = full_first, full_strong
        size = (len(centers), n)
        values, costs, variances = np.zeros(size), np.zeros(size), np.full(size, np.inf)
        values[:, time_mask], costs[:, time_mask], variances[:, time_mask] = centers, loss, variance
        centers, loss, variance = values, costs, variances
    ar, sigma = np.zeros(2), sigma0
    indices = np.flatnonzero(strong[2:] & strong[1:-1] & strong[:-2]) + 2
    if len(indices) >= 8:
        design = np.column_stack((first[indices - 1], first[indices - 2]))
        y = first[indices]
        normal = design.T @ design
        ridge = max(np.trace(normal) / len(indices), EPS**2)
        ar = linalg.solve(normal + ridge * np.eye(2), design.T @ y, assume_a="pos", check_finite=False)
        poles = np.roots(np.r_[1, -ar])
        ar = -np.poly(poles / np.maximum(1, np.abs(poles))).real[1:]
        innovations = y - design @ ar
        sigma = 1.4826 * np.median(np.abs(innovations - np.median(innovations)))
    sigma = max(sigma, noise_floor)
    factor = _ar_factor(n, ar)
    precision = factor.T @ factor / max(sigma**2, np.spacing(fringe)**2)
    diagonal = precision.diagonal()
    e = first
    for _ in range(4):
        for start in range(3):
            ids = slice(start, None, 3)
            predicted = e[ids] - (precision[ids, :] @ e) / diagonal[ids]
            e[ids] = _select_branch(centers[:, ids], loss[:, ids], variance[:, ids], predicted, diagonal[ids])
    if not np.all(strong):
        dark = ~strong
        e[dark] = -linalg.solve(precision[np.ix_(dark, dark)], precision[np.ix_(dark, strong)] @ e[strong],
                                assume_a="pos", check_finite=False)
    return e, ar, sigma, strong


def _profile_normal(ref, z, height, table):
    """消去各参考块的背景、增益和高度后，得到可见曝光的位移法方程。"""
    noise = ref.noise
    residual, amp, wave, derivative = reference_residual(ref.raw, z, height, table)
    residual /= noise
    u = amp / noise * derivative
    f = row_unit(center_rows(wave))
    up = nuisance(u, f)
    ih = np.maximum(row_square(up), TINY)
    qh = up / np.sqrt(ih)[:, None]
    uf, uh = u * f, u * qh
    information = symmetric(np.diag((u*u).sum(axis=0)) - (u.T @ u)/u.shape[1] - uf.T @ uf - uh.T @ uh)
    reduced_residual = residual - qh * (qh * residual).sum(axis=1, keepdims=True)
    score = (u * reduced_residual).sum(axis=0)
    return information, score, u, up, ih, residual


def _coupled_correction(ref, line, e, height, table, fringe, ar, sigma, t, *, frames=None):
    if sigma <= 0:
        return e, height, 0.
    n = len(e)
    factor = _ar_factor(n, ar)
    q = factor.T @ factor / sigma**2
    x = np.column_stack((np.ones(n), t))
    qx = q @ x
    bt = linalg.solve(x.T @ qx, qx.T, assume_a="pos", check_finite=False)
    precision = symmetric(q - qx @ bt)
    # 改进版每列仅影响该间隔之后的帧。灰度残差只落在有观测的行上。
    intervals = frames is not None
    if intervals:
        basis = np.tri(n, n-1, k=-1)
    else:
        frames = slice(None)
        basis = linalg.null_space(np.ones((1, n)))
    noise = ref.noise
    for _ in range(5):
        information, score, u, up, ih, residual = _profile_normal(
            ref, line[frames] + e[frames], height, table)
        if intervals:
            all_info, all_score = np.zeros((n, n)), np.zeros(n)
            all_info[np.ix_(frames, frames)] = information
            all_score[frames] = score
            information, score = all_info, all_score
        a = basis.T @ (information + precision) @ basis
        dz = basis @ (pinv_absolute(a, EPS * max(a.shape) * linalg.norm(a, 2)) @
                      (basis.T @ (score - precision @ e)))
        dh = (up * (u * dz[frames] - residual)).sum(axis=1) / ih
        # 仅用共同零点消除对迭代步幅的影响，不平移任一条纹段。
        common = dz.mean() if intervals else 0.
        alpha = min(1., fringe / (5 * max(np.max(np.abs(dz-common)), np.max(np.abs(dh-common)), EPS)))
        before = np.sum(residual**2) + e @ precision @ e
        for _ in range(8):
            ee, hh = e + alpha * dz, height + alpha * dh
            trial = reference_residual(ref.raw, line[frames] + ee[frames], hh, table)[0] / noise
            if np.sum(trial**2) + ee @ precision @ ee <= before:
                e, height = ee, hh
                break
            alpha *= .5
        else:
            break
        if np.max(np.abs(alpha * dz)) < 1e-6:
            break
    beta = bt @ e
    return e - x @ beta, height - beta[0], beta[1]


def optical_clock(ref, step, wavelength, width, visible):
    """先拟合平均步进和谱宽，再用得分判断是否需要周期或逐帧初始化。"""
    n = ref.raw.shape[1]
    t = np.arange(n, dtype=float) - (n - 1) / 2
    origin, period, fringe = (n - 1) * step / 2, 2 * n * step, wavelength / 2
    table = _table(period, step, wavelength, width, 0.)
    height = _height_start(ref, t * step + origin, table, step, fringe)
    offset, osc = np.zeros(n), np.empty(0)
    args = (wavelength, step, period, fringe)
    slope, width, phase, height, osc = _fit_line(ref, t, origin, offset, step, width, 0., height, *args, 10, osc)
    line = origin + t * slope
    table = _table(period, step, wavelength, width, phase)
    dynamic, score, information, support = _departs_from_line(ref, line, height, table, visible, fringe)
    if dynamic:
        proposal, effective = _periodic_start(t, score, information, support)
        if len(proposal):
            sp, w, ph, hp, proposal = _fit_line(ref, t, origin, offset, slope, width, phase, height, *args, 14, proposal)
            proposed_z = origin + t * sp + _oscillation(t, proposal)
            proposed_table = _table(period, step, wavelength, w, ph)
            base_res = reference_residual(ref.raw, line, height, table)[0] / ref.noise
            new_res = reference_residual(ref.raw, proposed_z, hp, proposed_table)[0] / ref.noise
            evidence = effective * np.log(np.sum(base_res**2) / max(np.sum(new_res**2), TINY))
            if evidence > 3 * np.log(effective) + 2 * np.log(n):
                slope, width, phase, height, osc = sp, w, ph, hp, proposal
                dynamic = _departs_from_line(ref, proposed_z, hp, proposed_table, visible, fringe)[0]
    used = np.ones(n, dtype=bool)
    if dynamic:
        for _ in range(5):
            previous = offset
            table = _table(period, step, wavelength, width, phase)
            line = origin + t * slope + _oscillation(t, osc)
            offset, ar, sigma, used = _frame_profile(ref, line, height, table, fringe, visible, offset)
            offset, height, dslope = _coupled_correction(ref, line, offset, height, table, fringe, ar, sigma, t)
            slope, width, phase, height, osc = _fit_line(ref, t, origin, offset, slope + dslope, width, phase,
                                                         height, *args, 4, osc)
            if np.max(np.abs(offset - previous)) < 1e-5:
                break
    z = origin + t * slope + _oscillation(t, osc) + offset
    table = _table(period, step, wavelength, width, phase)
    _, amp, _, derivative = reference_residual(ref.raw, z, height, table)
    information = ((amp / ref.noise * derivative)**2).sum(axis=0)
    return Clock(z - z[0], width, phase, dynamic, osc, used & visible & (information > (12 / fringe)**2))
