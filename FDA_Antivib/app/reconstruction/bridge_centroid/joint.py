"""移植 BridgeV2 的复谱、逐帧位移、参考高度联合最小二乘。"""

import numpy as np
from scipy import linalg
from scipy.optimize import minimize_scalar

from .model import EPS, TAU, TINY, amplitude, center_rows, fringe_field, pinv_absolute, row_square, row_unit, symmetric


class SpectrumGauge:
    """约束共同复谱的功率重心，同时固定总功率与线性谱相位的自由度。"""

    def __init__(self, q, center, basis):
        self.basis = basis
        self.center = center
        self.offset = (q - center) / center
        self.knots = self.offset[np.abs(basis).argmax(axis=0)]
        self.orthogonal, self.triangular = linalg.qr(basis, mode="economic", check_finite=False)
        self.real_basis = linalg.block_diag(basis, basis)

    def apply(self, spectrum):
        coefficients = linalg.solve_triangular(self.triangular, self.orthogonal.T @ spectrum, check_finite=False)
        for _ in range(30):
            weight = np.abs(spectrum)**2
            total = weight.sum()
            if total <= TINY:
                break
            error = self.offset @ weight / total
            if abs(error) < 5e-13:
                break
            tangent = self.basis @ (coefficients * self.knots)
            derivative = (self.offset - error) @ (2 * (spectrum.conj() * tangent).real) / total
            if not np.isfinite(derivative) or abs(derivative) < EPS:
                break
            step = np.clip(-error / derivative, -2, 2)
            coefficients *= np.exp(step * self.knots)
            spectrum = self.basis @ coefficients
        return spectrum / linalg.norm(spectrum)

    def tangent_basis(self, q, spectrum):
        directions = np.column_stack((spectrum, 1j * q * spectrum, (q - self.center) * spectrum))
        directions /= np.maximum(np.linalg.norm(directions, axis=0), EPS)
        constraints = np.vstack((directions.real, directions.imag)).T @ self.real_basis
        return self.real_basis @ linalg.null_space(constraints)


def _spectrum_normal(sample, delay, weight, residual, slope, wu, hu):
    n = len(sample)
    weighted = weight * delay
    hermitian = (sample.conj().T @ sample) * (weighted.conj().T @ weighted)
    sym = (sample.T @ sample) * (weighted.T @ weighted)
    cross = -(hermitian + sym).imag
    gram = .5 * np.block([[(hermitian + sym).real, cross], [cross.T, (hermitian - sym).real]])
    coupling = (slope.T @ weighted) * sample
    for component in (np.ones_like(wu) / np.sqrt(n), wu, hu):
        projected = weighted * (component @ sample)
        columns = np.column_stack((projected.real, -projected.imag))
        gram -= columns.T @ columns
        coupling -= (slope * component).T @ projected
    rhs = (weighted * (residual @ sample)).sum(axis=0)
    return np.column_stack((coupling.real, -coupling.imag)), symmetric(gram), np.r_[rhs.real, -rhs.imag]


def _motion_precision(information, score, z, osc, frames, constraint, fringe):
    t = frames - frames.mean()
    trend = (np.column_stack((np.ones_like(t), t)) if constraint is None else
             np.column_stack((constraint, t)))
    if len(osc):
        trend = np.column_stack((trend, np.cos(osc[2] * t), np.sin(osc[2] * t)))
    inside = np.diag(information) > 0
    n = len(z)
    zero = np.zeros((n, n))
    if inside.sum() < trend.shape[1] + 4:
        return zero, np.inf, 0
    a = information[np.ix_(inside, inside)]
    b = score[inside]
    basis = linalg.orth(trend[inside])
    ab = a @ basis
    small = basis.T @ ab
    profiled = ab @ pinv_absolute(small, np.sqrt(EPS) * linalg.norm(small, 2))
    eigenvalues, eigenvectors = linalg.eigh(symmetric(a - profiled @ ab.T), check_finite=False)
    reduced_score = b - profiled @ (basis.T @ b)
    active = eigenvalues > max(np.sqrt(EPS) * np.max(np.abs(eigenvalues)), (32 / fringe)**2)
    vectors, f = eigenvectors[:, active], eigenvalues[active]
    delta = (vectors.T @ reduced_score) / f
    useful = np.isfinite(delta) & (np.abs(delta) < fringe / 4)
    count = int(useful.sum())
    if count < 4:
        return zero, np.inf, count
    noise = 1 / f[useful]
    y = vectors[:, useful].T @ z[inside] + delta[useful]
    y2 = y*y
    upper = max(y2.max(), EPS)

    def loss(value):
        return np.sum(np.log(value + noise) + y2 / (value + noise))

    variance = minimize_scalar(loss, bounds=(0, upper), method="bounded",
                               options={"xatol": max(EPS, upper * 1e-8)}).x
    sigma = np.sqrt(max(variance, np.median(noise)))
    q = linalg.orth(trend)
    return symmetric((np.eye(n) - q @ q.T) / sigma**2), sigma, count


def _observe_contrasts(contrasts, vec, f, resolved):
    coefficient = contrasts @ vec
    null_part = (coefficient[:, ~resolved]**2).sum(axis=1)
    sd = np.sqrt(np.maximum(0, coefficient[:, resolved]**2 @ (1 / f[resolved])))
    return sd, null_part < np.sqrt(EPS) * len(vec)


def observable(information, fringe):
    """用未加正则的数据矩阵判断相对位置和相邻增量是否可观测。"""
    n = len(information)
    anchor = int(np.argmax(np.diag(information)))
    indices = np.arange(n) != anchor
    f, vec = linalg.eigh(symmetric(information[np.ix_(indices, indices)]), check_finite=False)
    resolved = f > np.max(np.abs(f)) * EPS * n * 8
    basis = np.eye(n)[:, indices]
    sd, supported = _observe_contrasts(basis, vec, f, resolved)
    step_sd, supported_steps = _observe_contrasts(np.diff(basis, axis=0), vec, f, resolved)
    observed = supported & (sd < fringe / 4)
    edge = supported_steps & (step_sd < fringe / 4) & observed[:-1] & observed[1:]
    sd[~observed], step_sd[~edge] = np.nan, np.nan
    return observed, edge, sd, step_sd, anchor


def _motion_modes(matrix, basis, frames, dynamic, fringe, n):
    reduced = symmetric(basis.T @ matrix @ basis) if basis is not None else matrix
    f, vectors = linalg.eigh(reduced, check_finite=False)
    keep = f > max(np.max(np.abs(f)) * n * EPS, (1 / fringe)**2)
    if not np.any(keep):
        return None, None
    v = vectors[:, keep] if basis is None else basis @ vectors[:, keep]
    if not dynamic:
        direction = frames - frames.mean()
        if basis is not None:
            direction = basis @ (basis.T @ direction)
        if linalg.norm(direction) > EPS:
            v = (direction / linalg.norm(direction))[:, None]
            return v, np.array([max((v.T @ matrix @ v).item(), EPS)])
    return v, f[keep]


def _order_shift(z, frames, fringe):
    """沿连续曝光展开位移残差的相位，每个条纹段保留自身的基准级次。"""
    shift = np.zeros_like(z)
    boundaries = np.r_[0, np.flatnonzero(np.diff(frames) != 1) + 1, len(frames)]
    for lo, hi in zip(boundaries[:-1], boundaries[1:], strict=True):
        if hi - lo < 3:
            continue
        steps = np.diff(z[lo:hi])
        # 反射式干涉的机械位移周期是 π/K0。只改变另一次拟合的初值，
        # 不把名义步长当作观测，也不要求扫描单调或排除大振动。
        turns = np.rint((steps - np.median(steps)) / fringe)
        orders = np.r_[0., np.cumsum(turns)]
        shift[lo:hi] = (np.rint(np.median(orders)) - orders) * fringe
    return shift


def joint_fit(ref, z, height, q, spectrum, gauge, dynamic, osc, frames, basis=None, constraint=None):
    """保留原求解。仅在相邻位移存在整周期歧义时，比较相同目标下的另一局部解。"""
    args = (gauge, dynamic, osc, frames, basis, constraint)
    first = _fit_once(ref, z, height, q, spectrum, *args)
    pos, h, spec, fit, _, motion = first
    if not dynamic:
        return first[:5]
    shift = _order_shift(pos, frames, TAU / gauge.center)
    if not np.any(shift):
        return first[:5]
    if constraint is not None:
        # 分离条纹段的均值由桥接模型固定，重启也须满足相同约束。
        shift -= constraint @ (constraint.T @ shift)
    edges = np.flatnonzero((np.diff(frames) == 1) & (np.abs(np.diff(shift)) > TAU / (2 * gauge.center)))
    # 固定原解末次估计的运动方差，防止仅因惩罚权重不同而选中另一个解。
    retry = _fit_once(ref, pos + shift, h, q, spec, *args, fixed_motion=motion)
    alt = retry[3]
    accepted = bool(alt["converged"] and alt["dataLoss"][-1] < fit["dataLoss"][-1]
                    and alt["objective"][-1] < fit["objective"][-1])
    best = retry if accepted else first
    best[3]["orderCheck"] = dict(accepted=accepted, fromFrames=frames[edges] + 1,
                                 otherFit=fit if accepted else alt,
                                 firstPositionNm=1000 * pos, firstUpdates=fit["parameterUpdates"],
                                 retryUpdates=alt["parameterUpdates"],
                                 firstLoss=fit["dataLoss"][-1], secondLoss=alt["dataLoss"][-1],
                                 firstCost=fit["objective"][-1], secondCost=alt["objective"][-1])
    return best[:5]


def _fit_once(ref, z, height, q, spectrum, gauge, dynamic, osc, frames, basis, constraint,
              fixed_motion=None, *, fixed_positions=False, intervals=None):
    n = len(z)
    raw = center_rows(ref.raw)
    weights = 1 / ref.noise
    fringe = TAU / gauge.center
    initial = z.copy()
    linked = intervals is not None and intervals.gaps is not None
    if linked:
        gap_j = intervals.gap_jacobian
        gap_normal = gap_j.T @ gap_j
    precision, sigma, motion_modes = (fixed_motion if fixed_motion is not None
                                      else (np.zeros((n, n)), np.inf, 0))
    trust, streak, accepted_steps = 1e-4, 0, 0
    status = "iteration limit"
    trace = {key: [] for key in ("objective", "dataLoss", "sigmaHistoryNm", "regularizerReset",
                                 "relativeDropHistory", "maxScaledUpdateHistory",
                                 "scaledGradientHistory", "gradientLimitHistory")}
    max_updates, refresh_after = 120, 4
    updates = []
    drop_limit, update_limit, consecutive_required = 1e-6, 1e-3, 2
    for iteration in range(max_updates + 1):
        wave, derivative, sample, delay = fringe_field(z, height, q, spectrum, derivative=True)
        amp = np.maximum(0, amplitude(wave, raw))
        residual = (raw - amp * wave) * weights
        g = derivative * (amp * weights)
        unit = row_unit(wave)
        gh = center_rows(g)
        gh -= (unit * gh).sum(axis=1, keepdims=True) * unit
        nh = np.maximum(row_square(gh), EPS)
        hu = gh / np.sqrt(nh)[:, None]
        rh = (gh * residual).sum(axis=1)
        r = residual - hu * (hu * residual).sum(axis=1, keepdims=True)
        gu, gv = g * unit, g * hu
        g_normal = np.diag((g*g).sum(axis=0)) - (g.T @ g)/n - gu.T @ gu - gv.T @ gv
        g_score = (g * r).sum(axis=0)
        c, d, gs = _spectrum_normal(sample, delay, amp * weights, r, g, unit, hu)
        ns = gauge.tangent_basis(q, spectrum)
        c, d, gs = c @ ns, ns.T @ d @ ns, ns.T @ gs
        eig, u = linalg.eigh(symmetric(d), check_finite=False)
        use = eig > max(1, np.sqrt(EPS) * np.max(np.abs(eig), initial=0))
        f_spec, v_spec = eig[use], u[:, use]
        inverse = (v_spec / f_spec) @ v_spec.T
        information = symmetric(g_normal - c @ inverse @ c.T)
        score = g_score - c @ (inverse @ gs)
        refresh = fixed_motion is None and dynamic and iteration in (0, refresh_after)
        if refresh:
            precision, sigma, motion_modes = _motion_precision(information, score, z, osc, frames, constraint, fringe)
            streak = 0
        drift = precision @ z
        data_loss = float(np.sum(residual**2))
        val = data_loss + z @ drift
        normal = precision
        if linked:
            # 距离等式已在间隔变量中精确消元。这里只计入暗区预测改动的代价。
            normal = precision + gap_normal
            drift = drift + gap_j.T @ intervals.gaps.residual(intervals.steps)
            val += intervals.gap_cost(intervals.steps)
        score -= drift
        trace["objective"].append(val)
        trace["dataLoss"].append(data_loss)
        trace["sigmaHistoryNm"].append(1000 * sigma)
        trace["regularizerReset"].append(refresh)
        for key in ("relativeDropHistory", "maxScaledUpdateHistory", "scaledGradientHistory", "gradientLimitHistory"):
            trace[key].append(np.nan)
        if streak >= consecutive_required:
            status = "converged"
            break
        if iteration == max_updates:
            break
        # 仅留出对照的固定名义位置模型没有运动自由度。正式重建沿用原求解路径。
        if intervals is not None and not dynamic:
            # 无动态证据时只更新可估间隔共有的步长增量，不改变预测间隔。
            v = (intervals.uniform / linalg.norm(intervals.uniform))[:, None]
            f = np.array([max((v.T @ (information + normal) @ v).item(), EPS)])
        elif fixed_positions:
            v, f = np.empty((n, 0)), np.empty(0)
        else:
            v, f = _motion_modes(symmetric(information + normal), basis, frames, dynamic, fringe, n)
        if v is None:
            status = "insufficient information"
            break
        gproj = v.T @ score
        gradient = np.sqrt(max(0, np.sum(gproj**2 / f) + gs @ inverse @ gs + np.sum(rh**2 / nh)))
        trace["scaledGradientHistory"][-1] = gradient
        accepted = False
        for _ in range(8):
            lm_s = (v_spec / (f_spec + trust * np.max(eig, initial=0))) @ v_spec.T
            if fixed_positions:
                delta_z = np.zeros_like(z)
            else:
                lm_h = v.T @ (g_normal - c @ lm_s @ c.T + normal) @ v
                delta_z = v @ linalg.solve(lm_h + trust * f.max() * np.eye(len(lm_h)),
                                           v.T @ (g_score - c @ lm_s @ gs - drift), check_finite=False)
            if intervals is not None:
                delta_steps = intervals.increments(delta_z)
            delta_s = ns @ (lm_s @ (gs - c.T @ delta_z))
            ds = delta_s[:len(q)] + 1j * delta_s[len(q):]
            change = ((delay * ds) @ sample.T).real * (amp * weights)
            delta_h = ((gh * (g * delta_z + change)).sum(axis=1) - rh) / nh
            alpha = min(1, np.pi / (2 * q.max() *
                                    max(np.max(np.abs(delta_z)), np.max(np.abs(delta_h)), EPS)))
            for _ in range(12):
                trial_s = gauge.apply(spectrum + alpha * ds)
                if intervals is None:
                    trial_z = z + alpha * delta_z
                else:
                    trial_steps, trial_z = intervals.propose(delta_steps, alpha)
                trial_h = height + alpha * delta_h
                trial_wave = fringe_field(trial_z, trial_h, q, trial_s)
                trial_residual = (raw - np.maximum(0, amplitude(trial_wave, raw)) * trial_wave) * weights
                value = np.sum(trial_residual**2) + trial_z @ precision @ trial_z
                if linked:
                    value += intervals.gap_cost(trial_steps)
                if value <= val:
                    accepted = True
                    break
                alpha *= .5
            if accepted:
                break
            trust *= 10
        if not accepted:
            status = "local stagnation"
            break
        # 只记录接受的更新，复谱用重心约束与归一化完成后的实际结果。
        # 位移与参考高度原单位为 μm，图上按 nm 给出均方根变化量。
        updates.append((linalg.norm(trial_s - spectrum) / max(linalg.norm(spectrum), EPS),
                        1000 * np.sqrt(np.mean((trial_z - z)**2)),
                        1000 * np.sqrt(np.mean((trial_h - height)**2))))
        if intervals is not None:
            intervals.steps = trial_steps
        z, height, spectrum = trial_z, trial_h, trial_s
        trust = max(trust / 2, 1e-9)
        accepted_steps += 1
        scaled_update = max(np.max(np.abs(alpha * delta_z)) * gauge.center,
                            np.max(np.abs(alpha * delta_h)) * gauge.center, linalg.norm(alpha * ds))
        relative_drop = (val - value) / max(val, 1)
        grad_limit = np.sqrt(len(f) + len(gs) + len(height)) * .1
        trace["relativeDropHistory"][-1] = relative_drop
        trace["maxScaledUpdateHistory"][-1] = scaled_update
        trace["gradientLimitHistory"][-1] = grad_limit
        small = relative_drop <= drop_limit and scaled_update < update_limit and gradient < grad_limit
        streak = streak + 1 if small and (not dynamic or iteration >= refresh_after) else 0

    result = {key: np.asarray(series) for key, series in trace.items()}
    result["parameterUpdates"] = np.asarray(updates, dtype=float).reshape(-1, 3)
    result.update(termination=status, iterations=iteration + 1, converged=status == "converged",
                  relativeDropLimit=drop_limit, scaledUpdateLimit=update_limit,
                  consecutiveRequired=consecutive_required,
                  acceptedSteps=accepted_steps, motionUpdateNm=1000 * (z - initial),
                  innovationSigmaNm=1000 * sigma, motionModes=motion_modes,
                  referenceWeightedResidualRMS=np.sqrt(data_loss / raw.size), referenceSamples=raw.size)
    return z, height, spectrum, result, information, (precision, sigma, motion_modes)
