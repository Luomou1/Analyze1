"""在相同波包观测约束内联立细化扫描位置与动态倾斜。"""
from copy import copy
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, lsmr
from .coherent_fit import perpendicular
from .reference_spectrum import reconstruct


def _reference_state(profiles, clock, step, profile_y, horizontal):
    cube=np.asarray(profiles,float).transpose(0,2,1)
    vertical=np.asarray(profile_y)
    height = reconstruct(cube, clock, step, horizontal, vertical)
    if np.any(~np.isfinite(height)):
        raise ValueError('得分校准像素SVD缺测')
    observed = cube.reshape(-1, cube.shape[-1])
    q = clock.frequency
    x = np.tile(horizontal, len(vertical))
    y = np.repeat(vertical, cube.shape[1])
    delay = clock.axis - height.ravel()[:, None] + x[:, None] * clock.tilt[0] + y[:, None] * clock.tilt[1]
    basis = np.exp(1j * delay[:, :, None] * q)
    field = np.real(basis @ clock.source)
    derivative = np.real(basis @ (1j * q * clock.source))
    design = np.stack((np.ones_like(field), field), axis=-1)
    weight = 1 / np.maximum(observed.mean(axis=1)[:, None], 1.0)
    for _ in range(3):
        normal = np.einsum('pni,pn,pnj->pij', design, weight, design)
        rhs = np.einsum('pni,pn,pn->pi', design, weight, observed)
        coefficient = np.linalg.solve(normal, rhs[..., None])[..., 0]
        prediction = np.einsum('pni,pi->pn', design, coefficient)
        if np.any(prediction <= 0):
            raise ValueError('得分校准预测非正')
        weight = 1 / prediction
    motion = coefficient[:, 1, None] * derivative
    return observed, x, y, motion, weight, prediction, design


def _linear_step(clock, state, motion_basis):
    observed, x, y, motion, weight, prediction, design = state
    n = observed.shape[1]
    q = clock.frequency
    root = np.sqrt(weight)
    residual = (observed - prediction) * root
    nuisance = np.concatenate((design, motion[:, :, None]), axis=-1) * root[:, :, None]
    nuisance_q, _ = np.linalg.qr(nuisance, mode='reduced')

    def project(values):
        coeff = np.einsum('pni,pn->pi', nuisance_q, values)
        return values - np.einsum('pni,pi->pn', nuisance_q, coeff)
    information = np.sum(weight * motion ** 2, axis=0)
    active = clock.support & (information > 0.01 * information.max())
    nodes = np.flatnonzero(active)
    if len(nodes) < 8:
        raise ValueError('动态得分观测支持不足')
    local_basis = motion_basis(nodes)
    axis_basis = np.zeros((n, local_basis.shape[1]))
    axis_basis[nodes] = local_basis
    tilt_basis = np.zeros((n, len(nodes) - 1))
    tilt_basis[nodes] = perpendicular(np.ones(len(nodes)))
    columns = axis_basis.shape[1]
    tilt_columns = tilt_basis.shape[1]
    size = columns + 2 * tilt_columns
    weighted_motion = root * motion

    def unpack(vector):
        z = axis_basis @ vector[:columns]
        angular = vector[columns:].reshape(2, tilt_columns) @ tilt_basis.T
        return (z, angular)

    def matvec(vector):
        dz, dt = unpack(np.asarray(vector).ravel())
        return project(weighted_motion * (dz + x[:, None] * dt[0] + y[:, None] * dt[1])).ravel()

    def rmatvec(vector):
        values = weighted_motion * project(np.asarray(vector).reshape(observed.shape))
        blocks = [axis_basis.T @ values.sum(axis=0)]
        blocks.extend((tilt_basis.T @ (x @ values), tilt_basis.T @ (y @ values)))
        return np.concatenate(blocks)
    operator = LinearOperator((observed.size, size), matvec=matvec, rmatvec=rmatvec, dtype=float)
    projected = project(residual)
    rhs = rmatvec(projected)
    # P = I - QQᵀ。按有效帧形成投影后的正规矩阵，各空间分量只差权重 1、x、y。
    # 正定性和残差以实际算子检验，秩不足时仍用原始 LSMR 处理。
    rows = nodes
    sub = weighted_motion[:, rows]
    response = (sub[:, :, None] * nuisance_q[:, rows, :]).transpose(0,2,1)
    coefficients = [np.ones(len(x)), x, y]
    bases = [axis_basis[rows], tilt_basis[rows], tilt_basis[rows]]
    weighted = [(response * w[:,None,None]).reshape(-1,len(rows)) for w in coefficients]
    blocks = [[None] * len(bases) for _ in bases]
    for i, left in enumerate(bases):
        for j in range(i+1):
            diagonal = (coefficients[i]*coefficients[j]) @ (sub*sub)
            gram = np.diag(diagonal) - weighted[i].T @ weighted[j]
            blocks[i][j] = left.T @ gram @ bases[j]
            if i!=j:
                blocks[j][i] = blocks[i][j].T
    normal = np.block(blocks)
    iterations = 0
    condition = float(np.linalg.cond(normal))
    try:
        if condition > 1e10:
            raise np.linalg.LinAlgError('投影正规矩阵病态')
        solution = cho_solve(cho_factor(normal), rhs)
        if np.linalg.norm(rmatvec(matvec(solution)) - rhs) > 1e-8 * max(np.linalg.norm(rhs),1e-14):
            raise np.linalg.LinAlgError('投影正规方程残差过大')
    except np.linalg.LinAlgError:
        fallback = lsmr(operator, projected.ravel(), atol=1e-9, btol=1e-9, maxiter=2000)
        if fallback[1] not in (1,2):
            raise ValueError(f'动态得分线性反演未收敛：{fallback[1]}')
        solution, iterations = fallback[0], int(fallback[2])
    dz, dt = unpack(solution)
    max_phase = float(np.max(abs(dz + x[:, None] * dt[0] + y[:, None] * dt[1])) * q.max())
    info = {'score_iterations': iterations, 'normal_condition': condition, 'maximum_phase_update': max_phase}
    loss = float(np.sum(weight * (observed - prediction) ** 2) / observed.size)
    return (dz, dt, info, loss, prediction)

def correct(profiles, clock, step, profile_y, motion_basis, profile_x):
    current=copy(clock)
    current.tilt=np.zeros((2,len(clock.axis)))
    history = []
    converged = False
    state = _reference_state(profiles, current, step, profile_y, profile_x)
    for iteration in range(384):
        dz, dt, detail, old_loss, old_prediction = _linear_step(current, state, motion_basis)
        maximum = detail['maximum_phase_update']
        if maximum < 0.0001:
            converged = True
            break
        factor = min(1.0, 0.2 / maximum)
        for backtrack in range(24):
            trial=copy(current)
            trial.axis=current.axis+factor*dz
            trial.tilt=current.tilt+factor*dt
            trial_state = _reference_state(profiles,trial,step,profile_y,profile_x)
            raw, prediction = trial_state[0], trial_state[5]
            # 固定本次光强方差比较真实计数残差，避免权重变化制造下降。
            new_loss = float(np.mean((raw - prediction) ** 2 / old_prediction))
            if new_loss <= old_loss + 1e-11 * max(1.0, old_loss):
                break
            factor *= 0.5
        else:
            raise ValueError('动态光程得分更新无法降低原光强误差')
        current = trial
        state = trial_state
        history.append({'iteration': iteration, 'before': old_loss, 'after': new_loss, 'scale': factor, 'phase_update': factor * maximum, 'lsmr_iterations': detail['score_iterations']})
        if old_loss - new_loss < 1e-09 * max(old_loss, 1e-10) or factor * maximum < 0.0001:
            converged = True
            break
    if not converged:
        raise ValueError(f'动态光程信赖域尚未收敛：{history[-1]}')
    current.iterations=len(history)
    return current
