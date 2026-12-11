"""以计数加权的频谱及其协方差估计参考像素高度。"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpocon


def _svd_state(observed,design):
    weight=np.ones(len(observed))
    for _ in range(2):
        root=np.sqrt(weight)
        u,s,vh=np.linalg.svd(root[:,None]*design,full_matrices=False)
        if len(s)<design.shape[1] or s[-1]<s[0]/1e6:
            raise ValueError('加权SVD反演病态或缺少观测')
        coefficient=(vh.T/s)@(u.T@(root*observed))
        prediction=design@coefficient
        if np.min(prediction)<=0:raise ValueError('SVD光度预测不是正强度')
        weight=1/prediction
    covariance=(vh.T/s**2)@vh
    return coefficient[1:],np.linalg.inv(covariance[1:,1:])


def _height_from_precision(data, precision, q, source, period):
    k = len(q)
    c = data[:k] - 1j * data[k:]
    aligned = c * np.exp(-1j * np.angle(source))
    spacing = np.diff(q)
    if not np.allclose(spacing, spacing[0]):
        raise ValueError('相干谱节点必须连续等距')
    coarse = -np.angle(np.sum(aligned[1:] * aligned[:-1].conj())) / spacing[0] % period
    weight = abs(c) * abs(source)
    qmean = np.sum(weight * q) / weight.sum()
    height = coarse - np.angle(np.sum(c * source.conj() * np.exp(1j * q * coarse))) / qmean

    def state(h):
        value = source * np.exp(-1j * q * h)
        vector = np.r_[value.real, -value.imag]
        slope = np.r_[q * value.imag, q * value.real]
        dual = precision @ vector
        denominator = vector @ dual
        amplitude = dual @ data / denominator
        residual = data - amplitude * vector
        slope = amplitude * (slope - vector * (dual @ slope) / denominator)
        information = slope @ precision @ slope
        cost = residual @ precision @ residual
        return (cost, residual, slope, information, amplitude)
    converged = False
    for iteration in range(50):
        cost, residual, slope, information, amplitude = state(height)
        if information <= 1e-12 or amplitude <= 0:
            raise ValueError('缺少正相干延迟信息')
        update = slope @ precision @ residual / information
        if abs(update) < 1e-07:
            converged = True
            break
        update = np.clip(update, -np.pi / (2 * qmean), np.pi / (2 * qmean))
        factor = 1.0
        for _ in range(20):
            if state(height + factor * update)[0] <= cost + 1e-12 * max(cost, 1.0):
                height += factor * update
                break
            factor *= 0.5
        else:
            raise ValueError('谱延迟更新没有下降方向')
    if not converged:
        raise ValueError('相干谱延迟未收敛')
    return height


def spectral_state(raw, design):
    w = np.ones(len(raw))
    norm = coef = None
    for j in range(2):
        norm = design.T @ (w[:, None] * design)
        fac = cho_factor(norm, lower=True, check_finite=False)
        cond, info = dpocon(fac[0], np.linalg.norm(norm, 1), uplo='L')
        if info or cond < 1e-09:
            raise np.linalg.LinAlgError('需要秩揭示分解')
        coef = cho_solve(fac, design.T @ (w * raw), check_finite=False)
        model = design @ coef
        if model.min() <= 0:
            raise ValueError('参考谱产生非正光强')
        if j == 0:
            w = 1 / model
    return (coef[1:], norm[1:, 1:] - np.outer(norm[1:, 0], norm[0, 1:]) / norm[0, 0])


def reconstruct(cube,clock,step,xaxis,yaxis):
    xx,yy=np.meshgrid(xaxis,yaxis);n=cube.shape[-1];h=np.empty(xx.size);q=clock.frequency;period=n*step
    for i,raw in enumerate(cube.reshape(-1,n)):
        t=clock.axis+xx.ravel()[i]*clock.tilt[0]+yy.ravel()[i]*clock.tilt[1];phase=t[:,None]*q
        design=np.c_[np.ones(n),np.cos(phase),np.sin(phase)]
        try:
            data,precision=spectral_state(raw,design)
            h[i]=_height_from_precision(data,precision,q,clock.source,period)
        except (np.linalg.LinAlgError,ValueError):
            # 近秩亏或线搜索临界时，对原始加权设计矩阵直接做 SVD。
            data,precision=_svd_state(raw,design)
            h[i]=_height_from_precision(data,precision,q,clock.source,period)
    return h.reshape(xx.shape)
