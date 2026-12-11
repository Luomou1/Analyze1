"""在波包约束内联合估计共同复谱、参考高度和逐帧位移。"""
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize
from scipy.signal import hilbert
from .count_kernel import make_objective


def perpendicular(vector):
    direction=np.zeros(len(vector));direction[-1]=1.
    direction-=vector/np.linalg.norm(vector)
    direction/=np.linalg.norm(direction)
    return (np.eye(len(vector))-2*np.outer(direction,direction))[:,:-1]


def initial_coefficients(observed,axis,sigma,frequency):
    phase=axis[:,None]*frequency
    design=np.c_[np.ones(len(axis)),np.cos(phase),np.sin(phase)]
    u,s,vh=np.linalg.svd(design,full_matrices=False)
    if len(s)<design.shape[1] or s[-1]<s[0]/1e6:
        raise ValueError('扫描轴的SVD谱反演病态或观测不足')
    whitened=observed.T/sigma
    inverse=(vh.T/s)@u.T
    return inverse@whitened


def exact_loss(axis,height,source,observed,sigma,frequency):
    """用完整复指数复核优化器所用周期插值表的目标值。"""
    basis = np.exp(1j * axis[:, None] * frequency)
    rotated = source * np.exp(-1j * height[:, None] * frequency)
    wave = (rotated @ basis.T).real
    wave -= wave.mean(axis=1, keepdims=True)
    target = observed - observed.mean(axis=1, keepdims=True)
    amplitude = np.sum(wave * target, axis=1) / np.sum(wave ** 2, axis=1)
    residual = (target - amplitude[:, None] * wave) / sigma[:, None]
    return float(np.mean(residual ** 2))


def fit(profiles,step,measured_axis,motion_basis):
    values=np.asarray(profiles,float).transpose(0,2,1)
    observed = values.reshape(-1, values.shape[-1])
    p, n = observed.shape
    axis0 = measured_axis.copy()
    tails = np.c_[observed[:, :12], observed[:, -12:]]
    background = np.mean(tails, axis=1)
    differences = np.c_[np.diff(observed[:, :12], axis=1), np.diff(observed[:, -12:], axis=1)]
    noise = np.maximum(np.var(differences, axis=1) / 2, 1.0)
    sigma = np.sqrt(np.maximum(background, 1.0) * np.median(noise / np.maximum(background, 1.0)))
    envelope = abs(hilbert(observed - background[:, None], axis=1))
    energy = np.maximum(envelope ** 2 - 2 * noise[:, None], 0.0)
    if np.any(energy.sum(axis=1) <= 0):
        raise ValueError('校准像素没有有效条纹能量')
    coarse = np.sum(energy * axis0, axis=1) / energy.sum(axis=1)
    active = ((envelope > 10 * sigma[:, None]) & (envelope > 0.2 * envelope.max(axis=1)[:, None])).sum(axis=0) >= max(8, int(0.02 * p))
    change = np.diff(np.r_[False, active, False].astype(int))
    begin, end = (np.flatnonzero(change == 1), np.flatnonzero(change == -1))
    if not len(begin) or max(end - begin) < 8:
        raise ValueError('没有连续扫描观测支持')
    block = np.argmax(end - begin)
    support = np.zeros(n, bool)
    support[begin[block]:end[block]] = True
    length = n * step
    low, high = (4 * np.pi * np.sqrt(1 - 0.3 ** 2) / 0.72, 4 * np.pi / 0.43)
    bins = np.arange(max(1, int(np.floor(low * length / (2 * np.pi))) - 2), int(np.ceil(high * length / (2 * np.pi))) + 3)
    frequency = 2 * np.pi * bins / length
    count = len(frequency)
    c = initial_coefficients(observed, axis0, sigma, frequency)
    spectrum = c[1:1 + count].T - 1j * c[1 + count:].T
    selected = np.arange(count)
    q = frequency[selected]
    k = len(q)
    if k < 5:
        raise ValueError('相干谱的可信频带不足')
    aligned = spectrum[:, selected] * np.exp(1j * coarse[:, None] * q)
    source = aligned.sum(axis=0)
    source /= np.linalg.norm(source)
    correction = np.angle(np.sum(aligned * source.conj(), axis=1)) / np.mean(q)
    coarse -= correction
    source = np.sum(spectrum[:, selected] * np.exp(1j * coarse[:, None] * q), axis=0)
    source /= np.linalg.norm(source)
    free = np.flatnonzero(support)
    coordinate_basis=motion_basis(free)
    pixels=perpendicular(np.ones(p))
    nz=coordinate_basis.shape[1]
    nh=nz+p-1
    count_loss=make_objective(observed,sigma,q,length)

    def unpack(x):
        axis=axis0.copy()
        axis[free]+=step*(coordinate_basis@x[:nz])
        height=coarse+step*pixels@x[nz:nh]
        raw=source+.1*(x[nh:nh+k]+1j*x[nh+k:])
        norm=np.linalg.norm(raw)
        return axis,height,raw/norm,norm

    def evaluate(x):
        axis,height,template,norm=unpack(x)
        loss,(dz,dh,ds)=count_loss(axis,height,template)
        ds=(ds-template*np.real(np.vdot(template,ds)))/norm
        gradient=np.concatenate((step*(coordinate_basis.T@dz[free]),step*pixels.T@dh,
                                 .1*ds.real,.1*ds.imag))
        return loss/10000,gradient/10000
    result = minimize(evaluate, np.zeros(nh+2*k), jac=True, method='L-BFGS-B', options={'maxiter': 10000, 'gtol': 1e-10, 'ftol': 1e-13, 'maxls': 40, 'maxcor': 30})
    axis, height, template, _ = unpack(result.x)
    loss = exact_loss(axis,height,template,observed,sigma,frequency)
    if abs(loss-10000*result.fun) > 1e-6*max(1.,loss):
        raise ArithmeticError('快速光强目标与精确频谱目标不一致')
    if not result.success:
        raise ValueError(f'相干谱时钟未收敛：{result.message}; loss={loss:.6g}, gradient={np.max(abs(result.jac)):.6g}')
    return SimpleNamespace(axis=axis,support=support,frequency=frequency,
                           source=template,iterations=int(result.nit))
