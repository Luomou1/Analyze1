"""仅从训练像素估计非负线性方差律；以拟泊松偏差保持计数统计。"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


@dataclass(frozen=True,slots=True)
class NoiseLaw:
    intercept: float
    slope: float

    def variance(self,prediction):
        return np.maximum(self.intercept+self.slope*prediction,1.)

    def deviance(self,observed,prediction):
        variance = self.variance(prediction)
        delta = observed-prediction
        if self.slope<1e-12:
            return delta**2/variance
        relative = self.slope*delta/variance
        if np.any(relative<=-1):
            raise ValueError('拟泊松强度超出正方差域')
        factor = np.ones_like(relative)
        small = abs(relative)<1e-3
        r = relative[small]
        factor[small] = 1-r/3+r*r/6-r*r*r/10+r**4/15
        r = relative[~small]
        factor[~small] = 2*((1+r)*np.log1p(r)-r)/(r*r)
        return delta**2/variance*factor


def estimate(raw,prediction,training):
    x = prediction[training].ravel()
    residual = (raw-prediction)[training].ravel()
    if len(x)<256 or not np.isfinite(x).all() or not np.isfinite(residual).all():
        raise ValueError('需要足够的有限训练计数估计噪声方差')
    edges = np.quantile(x,np.linspace(0,1,17))
    means,variances = [],[]
    for i in range(16):
        mask = (x>=edges[i])&(x<=edges[i+1])
        if not mask.any():
            continue
        means.append(float(x[mask].mean()))
        variances.append(float(np.mean(residual[mask]**2)))
    coefficients = nnls(np.column_stack((np.ones(len(means)),np.asarray(means)/1000)),np.asarray(variances))[0]
    return NoiseLaw(max(float(coefficients[0]),1.),float(coefficients[1]/1000))
