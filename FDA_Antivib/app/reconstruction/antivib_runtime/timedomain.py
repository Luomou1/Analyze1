"""Antivib-T：光谱约束时域剖面与公共运动联合求解，QR/特征分解消元。"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TimeFit:
    heights: FloatArray
    positions: FloatArray
    rmse: FloatArray
    prediction: FloatArray
    losses: tuple[float, ...]
    rank: int


def make_wave(wavelength: FloatArray, intensity: FloatArray, na: float = .30) -> CubicSpline:
    """按波长积分，显式包含dλ权重；NA为轴对称均匀瞳假设。"""
    if (len(wavelength) < 16 or wavelength.shape != intensity.shape or
            np.any(np.diff(wavelength) <= 0) or np.any(intensity < 0) or
            not np.isfinite(wavelength).all() or not np.isfinite(intensity).all() or
            wavelength.min() <= 0 or intensity.sum() <= 0 or not 0 <= na < 1):
        raise ValueError('需要递增正波长、非负有效光谱和0<=NA<1')
    # 光谱重采样仅作用于源模型，绝不重采样采集帧。
    grid_lambda = np.linspace(wavelength[0], wavelength[-1], 192)
    spectral = np.interp(grid_lambda, wavelength, intensity)
    nodes, pupil = np.polynomial.legendre.leggauss(5)
    cosine = np.sqrt(1-(nodes+1)*na**2/2)
    omega = (4*np.pi*cosine[None, :]/(grid_lambda[:, None]/1000)).ravel()
    weight = (spectral*np.gradient(grid_lambda))[:, None]*pupil[None, :]/2
    weight = weight.ravel()/weight.sum()
    distance = np.linspace(-32, 32, 32001)
    value = np.empty(len(distance))
    for begin in range(0, len(distance), 512):
        value[begin:begin+512] = np.cos(distance[begin:begin+512, None]*omega)@weight
    return CubicSpline(distance, value, extrapolate=False)


def profile(raw: FloatArray, z: FloatArray, h: FloatArray, wave: CubicSpline,
            frames: NDArray[np.bool_] | None = None) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """逐点消去背景、线性漂移和幅值；不引入空间面形约束。"""
    n = len(z)
    active = np.ones(n, dtype=bool) if frames is None else frames
    distance = z[None, :]-h[:, None]
    fringe = wave(distance)
    if not np.isfinite(fringe).all():
        raise ValueError('距离超出±32μm源模型支持，拒绝外推')
    background = np.column_stack((np.ones(n), np.linspace(-1, 1, n)))
    # 背景的QR只做一次；消去二维背景后，幅值是独立的标量回归。
    # 与逐像素3×3求逆相同，但候选高度搜索不再重复分解大量小矩阵。
    q, r = np.linalg.qr(background[active], mode='reduced')
    signal = raw[:, active]
    selected = fringe[:, active]
    centered_y = signal-signal@q@q.T
    centered_f = selected-selected@q@q.T
    energy = np.sum(centered_f**2,axis=1)
    amplitude = np.divide(np.sum(centered_y*centered_f,axis=1),energy,
                          out=np.zeros(len(raw)),where=energy>1e-12)
    coefficients = np.linalg.solve(r,((signal-amplitude[:,None]*selected)@q).T).T
    prediction = coefficients@background.T+amplitude[:,None]*fringe
    derivative = amplitude[:, None]*wave(distance, 1)
    # 高度导数与位移导数反号；投影后才能用于逐点Gauss-Newton。
    local_j = -derivative[:, active]
    local_j -= local_j@q@q.T
    projection = np.divide(np.sum(local_j*centered_f,axis=1),energy,
                           out=np.zeros(len(raw)),where=energy>1e-12)
    local_j -= projection[:,None]*centered_f
    return prediction, derivative, local_j, amplitude


def initial_heights(raw: FloatArray, z: FloatArray, wave: CubicSpline) -> FloatArray:
    """解析包络只定位候选区，再用原始计数的模板目标挑选相位分支。"""
    envelope = abs(hilbert(raw-raw.mean(axis=1, keepdims=True), axis=1))**2
    envelope = gaussian_filter1d(envelope, 2., axis=1)
    weight = np.maximum(envelope-.15*envelope.max(axis=1, keepdims=True), 0.)
    center = np.sum(weight*z, axis=1)/np.maximum(weight.sum(axis=1), 1e-20)
    best = np.full(len(raw), np.inf)
    height = center.copy()
    for shift in np.linspace(-.65, .65, 131):
        candidate = np.clip(center+shift, z.min(), z.max())
        prediction, _, _, amplitude = profile(raw, z, candidate, wave)
        loss = np.mean((raw-prediction)**2, axis=1)
        accept = (amplitude > 0) & (loss < best)
        height[accept] = candidate[accept]
        best[accept] = loss[accept]
    return height


def refine(raw: FloatArray, z: FloatArray, initial: FloatArray, wave: CubicSpline,
           frames: NDArray[np.bool_] | None = None, iterations: int = 5) -> FloatArray:
    active = np.ones(len(z), dtype=bool) if frames is None else frames
    h = initial.copy()
    for _ in range(iterations):
        prediction, _, j, _ = profile(raw, z, h, wave, active)
        residual = (raw-prediction)[:, active]
        information = np.sum(j*j, axis=1)
        delta = np.divide(np.sum(j*residual, axis=1), information,
                          out=np.zeros(len(raw)), where=information > 1e-12)
        delta = np.clip(delta, -.025, .025)
        before = np.sum(residual**2, axis=1)
        pending = np.ones(len(raw), dtype=bool)
        for alpha in (1., .5, .25, .125):
            candidate = np.clip(h+alpha*delta, z.min(), z.max())
            trial = profile(raw, z, candidate, wave, active)[0]
            after = np.sum((raw-trial)[:, active]**2, axis=1)
            accept = pending & (after < before)
            h[accept] = candidate[accept]
            pending[accept] = False
        if np.max(abs(delta)) < 1e-7:
            break
    return h


def fit(raw: FloatArray, step: float, wave: CubicSpline, iterations: int = 10,
        seed: FloatArray | None = None, training: NDArray[np.bool_] | None = None,
        initial: FloatArray | None = None, rebranch: bool = True) -> TimeFit:
    """Schur消去每像素高度/光度后估计公共位移，冻结仿射规范及无支持帧。"""
    if raw.ndim != 2 or min(raw.shape) < 16 or not np.isfinite(raw).all() or not np.isfinite(step) or step <= 0:
        raise ValueError('需要有限二维光强及正步长')
    n = raw.shape[1]
    nominal = np.arange(n)*step
    z = nominal.copy() if seed is None else seed.copy()
    h = refine(raw, z, initial_heights(raw, z, wave) if initial is None else initial, wave)
    train = np.arange(len(raw)) % 2 == 0 if training is None else training
    loss_history = []
    rank = 0
    # 去除平移/尺度自由度：只恢复相对名义扫描的非仿射扰动。
    gauge = np.column_stack((np.ones(n), nominal-nominal.mean()))
    g, _ = np.linalg.qr(gauge, mode='reduced')
    projector = np.eye(n)-g@g.T
    for _ in range(iterations):
        prediction, derivative, _, amplitude = profile(raw[train], z, h[train], wave)
        residual = raw[train]-prediction
        rms = np.sqrt(np.mean(residual**2, axis=1))
        pixel_weight = np.minimum(1., np.median(rms)/np.maximum(rms, 1.))**2
        value = wave(z[None, :]-h[train, None])
        nuisance = np.stack((np.ones_like(value), np.broadcast_to(np.linspace(-1,1,n), value.shape),
                            value, derivative), axis=2)
        q, _ = np.linalg.qr(nuisance, mode='reduced')
        # diag(J)-JQ Q^T J 是消去逐点参数后的运动信息，未调用频谱SVD。
        reduced = derivative[:, :, None]*q
        normal = np.diag(np.sum(pixel_weight[:, None]*derivative**2, axis=0))
        normal -= np.einsum('pti,pui,p->tu', reduced, reduced, pixel_weight, optimize=True)
        residual -= np.einsum('pti,pi->pt', q, np.einsum('pti,pt->pi', q, residual))
        rhs = np.sum(pixel_weight[:, None]*derivative*residual, axis=0)
        projected = projector@normal@projector
        values, vectors = np.linalg.eigh((projected+projected.T)/2)
        keep = values > max(values[-1]*1e-5, 1e-8)
        rank = int(keep.sum())
        before = float(np.mean(pixel_weight*rms**2))
        loss_history.append(before)
        if rank == 0:
            break
        delta = projector@(vectors[:, keep]@((vectors[:, keep].T@(projector@rhs))/
                                              (values[keep]+.002*values[-1])))
        delta *= min(1., .02/max(abs(delta).max(), 1e-20))
        accepted = False
        for alpha in (1., .5, .25, .125):
            proposed = z+alpha*delta
            if np.max(abs(proposed-nominal)) > .12:
                continue
            candidate = refine(raw[train], proposed, h[train], wave, iterations=3)
            trial = profile(raw[train], proposed, candidate, wave)[0]
            after = float(np.mean(pixel_weight*np.mean((raw[train]-trial)**2, axis=1)))
            if after < before*(1-1e-8):
                z = proposed
                h = refine(raw, z, h, wave)
                accepted = True
                break
        if not accepted:
            break
    # 名义坐标上的局部最优可能错一个条纹周期。恢复公共坐标后重新搜索，
    # 只按每像素原始计数残差接受分支，不借用邻域高度或面形先验。
    return recover(raw,z,h,wave,tuple(loss_history),rank) if rebranch else TimeFit(
        h,z,np.sqrt(np.mean((raw-profile(raw,z,h,wave)[0])**2,axis=1)),
        profile(raw,z,h,wave)[0],tuple(loss_history),rank)


def recover(raw: FloatArray, z: FloatArray, initial: FloatArray, wave: CubicSpline,
            losses: tuple[float, ...] = (), rank: int = 0) -> TimeFit:
    """冻结共享模型后独立恢复像素高度，并复核非局部条纹分支。"""
    reconsidered = refine(raw,z,initial_heights(raw,z,wave),wave)
    h = initial.copy()
    prediction = profile(raw,z,h,wave)[0]
    trial = profile(raw,z,reconsidered,wave)[0]
    improved = np.sum((raw-trial)**2,axis=1) < np.sum((raw-prediction)**2,axis=1)
    h = np.where(improved,reconsidered,h)
    prediction = profile(raw, z, h, wave)[0]
    return TimeFit(h, z, np.sqrt(np.mean((raw-prediction)**2, axis=1)), prediction,
                   losses, rank)
