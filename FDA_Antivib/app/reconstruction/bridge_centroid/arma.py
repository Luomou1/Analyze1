"""帧间隔的 ARMA(p,1) 拟合和缺测预测。系数采用 x[t] = AR + e[t] - θ e[t-1]。"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


@dataclass(frozen=True)
class Motion:
    coefficients: tuple[float, ...]
    covariance: np.ndarray
    sigma_nm: float


def autocovariance(ar, theta, length):
    """单位创新方差的自协方差。前 p+1 项解 Yule-Walker 方程，其后用 AR 递推。"""
    order = len(ar)
    system = np.eye(order + 1)
    for i in range(order + 1):
        for j, coefficient in enumerate(ar, 1):
            system[i, abs(i-j)] -= coefficient
    rhs = np.zeros(order + 1)
    rhs[0] = 1 + theta*(theta-ar[0])
    rhs[1] = -theta
    gamma = np.empty(length)
    gamma[:order+1] = np.linalg.solve(system, rhs)
    for i in range(order+1, length):
        gamma[i] = ar @ gamma[i-order:i][::-1]
    return gamma


def conditional_map(gamma, valid):
    """用原始间隔编号计算两侧条件均值。缺口两端不视作连续采样。"""
    ids = np.flatnonzero(valid)
    other = np.flatnonzero(~valid)
    factor = cho_factor(gamma[np.abs(ids[:, None]-ids)], lower=True, check_finite=False)
    precision = cho_solve(factor, np.eye(len(ids)), check_finite=False)
    mapping = np.eye(len(valid))[:, ids]
    cross = gamma[np.abs(ids[:, None]-other)]
    mapping[other] = cho_solve(factor, cross, check_finite=False).T
    return mapping, precision


def fit_motion(steps_nm, valid, nominal_nm, order):
    """对有效间隔相对名义步长的差值做高斯极大似然估计，消去未知的创新方差。"""
    if order not in (1, 2):
        raise ValueError("仅支持 ARMA(1,1) 和 ARMA(2,1)。")
    ids = np.flatnonzero(valid)
    if len(ids) < 3:
        raise ValueError("连续有效帧间隔不足，无法估计运动模型。")
    x = steps_nm[ids]-nominal_nm
    if not np.isfinite(x).all():
        raise ValueError("有效步长含非有限值。")
    if np.linalg.norm(x) < 1e-8:
        # 无可分辨的步长扰动，条件均值就是名义步长。
        return Motion((0.,)*(order+1), np.eye(1, len(valid))[0], 0.)
    lags = np.abs(ids[:, None]-ids)
    n = len(ids)

    def likelihood(params, *, fitted=False):
        # 用偏自相关系数限制 AR 平稳性，返回诊断时再转换为实际的 φ。
        ar = params[:-1].copy()
        if order == 2:
            ar[0] -= ar[1]*ar[0]
        theta = params[-1]
        try:
            gamma = autocovariance(ar, theta, len(valid))
            factor = cho_factor(gamma[lags], lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            if fitted:
                raise
            return np.inf
        solved = cho_solve(factor, x, check_finite=False)
        variance = x @ solved / n
        if fitted:
            return Motion(tuple(map(float, (*ar, theta))), gamma, float(np.sqrt(variance)))
        return np.log(max(variance, 1e-18)) + 2*np.mean(np.log(np.diag(factor[0])))

    # 沿用实验时的三个起点，只按有效间隔的似然选解。
    attempts = []
    bounds = [(-.99999, .99999)]*order + [(0., 1.)]
    for theta in (.7, .1, .98):
        result = minimize(likelihood, np.r_[np.zeros(order), theta], method="L-BFGS-B", bounds=bounds)
        if result.success and np.isfinite(result.fun):
            attempts.append(result)
    if not attempts:
        raise ValueError(f"有效帧间隔的 ARMA({order},1) 估计未收敛。")
    return likelihood(min(attempts, key=lambda r: r.fun).x, fitted=True)


def predict_gaps(z, edges, cores, step, order):
    """仅重算两个独立条纹段之间的间隔（含两处交界），不替换首尾或段内孤立间隔。"""
    ranges = [(int(left[-1]), int(right[0])) for left, right in zip(cores, cores[1:])
              if right[0] > left[-1]+1]
    if not ranges:
        return z, None
    gaps = np.concatenate([np.arange(a, b) for a, b in ranges])
    valid = edges.copy()
    valid[gaps] = False
    d = np.diff(z)*1000
    base = step*1000
    motion = fit_motion(d, valid, base, order)
    ids = np.flatnonzero(valid)
    gamma = motion.covariance
    factor = cho_factor(gamma[np.abs(ids[:, None]-ids)], lower=True, check_finite=False)
    residual = cho_solve(factor, d[ids]-base, check_finite=False)
    d[gaps] = base + gamma[np.abs(gaps[:, None]-ids)] @ residual
    if not np.isfinite(d[gaps]).all():
        raise ValueError("暗区间隔预测失败。")
    info = dict(model=f"ARMA({order},1)", coefficients=motion.coefficients,
                sigmaNm=motion.sigma_nm, ranges=[(i+1, j+1) for i, j in ranges])
    return z[0] + np.r_[0., np.cumsum(d/1000)], info
