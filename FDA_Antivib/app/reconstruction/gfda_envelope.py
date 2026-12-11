"""包络移动方向的模型一致性：只选2π相位分支，不以质心输出高度。"""
from typing import Final,Literal

import numpy as np
from numpy.typing import NDArray
from app.reconstruction.high2g import PERIOD

FloatArray = NDArray[np.float64]
# 初始High2G相位坐标以2π/PERIOD量化；方向信号至少超过两个参考量化单位。
MIN_CENTROID_SHIFT: Final = 4*np.pi/PERIOD
MAX_RELATIVE_SPREAD: Final = .5
ABSOLUTE_MODEL_SPREAD: Final = .01


def _moments(coefficients: FloatArray,low: float,high: float,
             minimum_variation: float) -> FloatArray | None:
    """二次复包络的平方为四次多项式；精确积分，避免峰位置和评价网格误差。"""
    moments = np.empty(2)
    for column in range(2):
        cosine = coefficients[1:4,column][::-1]
        sine = coefficients[4:7,column][::-1]
        power = np.convolve(cosine,cosine)+np.convolve(sine,sine)
        degrees = np.arange(1,len(power)+1)
        total = float(np.sum(power*(high**degrees-low**degrees)/degrees))
        moment = float(np.sum(power*(high**(degrees+1)-low**(degrees+1))/(degrees+1)))
        roots = np.polynomial.polynomial.polyroots(np.arange(1,len(power))*power[1:])
        roots = roots[(abs(roots.imag)<1.e-8)&(roots.real>low)&(roots.real<high)].real
        probes = np.r_[low,high,roots]
        values = np.polynomial.polynomial.polyval(probes,power)
        maximum = float(values.max())
        if total <= 0 or maximum <= 0 or np.ptp(values)/maximum < minimum_variation:
            return None
        moments[column] = moment/total
    return moments


def direction_from_moments(q: FloatArray,signals: FloatArray,design: FloatArray,
                            coefficients: FloatArray,minimum_variation: float,
                            maximum_condition: float) -> Literal[-1,0,1]:
    """7项、含常量三次谐波、含包络三次谐波三种拟合方向一致才判定。"""
    envelopes = [coefficients]
    polynomial = np.column_stack((q*q,q,np.ones_like(q)))
    # 初始高度的周期畸变/静态对比度会产生三次谐波，不能让它伪造包络方向。
    for harmonic in (np.column_stack((np.cos(3*q),np.sin(3*q))),
                     np.column_stack((polynomial*np.cos(3*q[:,None]),
                                      polynomial*np.sin(3*q[:,None])))):
        extended = np.column_stack((design,harmonic))
        fitted,_,rank,singular = np.linalg.lstsq(extended,signals,rcond=None)
        if rank < extended.shape[1] or singular[-1] <= singular[0]/maximum_condition:
            return 0
        envelopes.append(fitted[:7])
    shifts = []
    for envelope in envelopes:
        moments = _moments(envelope,float(q.min()),float(q.max()),minimum_variation)
        if moments is None:
            return 0
        shifts.append(float(moments[1]-moments[0]))
    values = np.asarray(shifts)
    if np.min(abs(values)) < MIN_CENTROID_SHIFT or not np.all(np.sign(values)==np.sign(values[0])):
        return 0
    if np.ptp(values) > ABSOLUTE_MODEL_SPREAD+MAX_RELATIVE_SPREAD*np.max(abs(values)):
        return 0
    return 1 if values[0] > 0 else -1
