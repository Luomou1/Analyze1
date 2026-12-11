"""非均匀频谱联合反演：求谱系数，不把非正交的加权投影当作逆变换。"""
from functools import lru_cache
from typing import Final

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.gfda_phase import GfdaError

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
MAX_CONDITION: Final = 1.e5
REFERENCE_COUNT: Final = 2048
SOURCE_POWER_FLOOR: Final = 1.e-4
BACKGROUND_FACTOR: Final = 4.


@lru_cache(maxsize=4)
def _operator(positions: tuple[float,...], bins: tuple[int,...],
              step: float) -> ComplexArray:
    """同一轨迹只分解一次；同时拟合DC与全部实值正余弦分量。"""
    coords,frequencies = np.asarray(positions),np.asarray(bins)
    n = len(coords)
    omega = 2*np.pi*frequencies/(n*step)
    angles = (coords-coords[0])[:,None]*omega
    design = np.column_stack((np.ones(n),np.cos(angles),np.sin(angles)))
    u,singular,vh = np.linalg.svd(design,full_matrices=False)
    if (design.shape[1] > n or singular[-1] <= singular[0]/MAX_CONDITION):
        raise GfdaError('非均匀频谱观测不足、秩亏或病态；不能可靠反演该频带。')
    inverse = (vh.T/singular)@u.T
    count = len(frequencies)
    # 正指数谱为a+i*b，N/2确保均匀采样时与conj(rfft)同尺度。
    result = n/2*(inverse[1:count+1].T+1j*inverse[count+1:].T)
    result *= np.exp(1j*coords[0]*omega)
    result.setflags(write=False)
    return result


def spectral_operator(positions: FloatArray, bins: NDArray[np.int64],
                      step: float) -> ComplexArray:
    """边界校验后返回N×频点数的只读反演算子。"""
    if (positions.ndim != 1 or not np.isfinite(positions).all()
            or not np.isfinite(step) or step <= 0
            or bins.ndim != 1 or len(bins) < 3 or np.any(np.diff(bins) <= 0)
            or bins[0] < 1 or bins[-1] >= len(positions)/2):
        raise GfdaError('非均匀频谱的坐标、步长或物理频点配置无效。')
    return _operator(tuple(positions),tuple(int(value) for value in bins),step)


def projection_weights(positions: FloatArray,step: float) -> FloatArray:
    """源谱选带的密度补偿；仅排序坐标求权重，不改变强度帧与坐标对应关系。"""
    coords,inverse,counts = np.unique(positions,return_inverse=True,return_counts=True)
    if (len(coords) < 3 or not np.isfinite(coords).all()
            or not np.isfinite(step) or step <= 0):
        raise GfdaError('源谱选带需要至少三个不同的有限坐标及正步长。')
    volume = np.r_[coords[1]-coords[0],(coords[2:]-coords[:-2])/2,coords[-1]-coords[-2]]/step
    # 重复位置共同分配同一空间单元；SVD仍把每次曝光作为独立观测。
    return (volume/counts)[inverse]


def source_bins(flat: FloatArray, positions: FloatArray, step: float,
                fit_radius: int) -> NDArray[np.int64]:
    """根据参考信号的源谱与背景决定反演带宽，独立于最终相位拟合半宽。"""
    n = len(positions)
    bins = np.arange(2,n//2,dtype=np.int64)
    selected = flat[::max(1,int(np.ceil(len(flat)/REFERENCE_COUNT)))].astype(float)
    centered = selected-np.median(selected,axis=1,keepdims=True)
    norms = np.sqrt(np.sum(centered**2,axis=1,keepdims=True))
    centered = np.divide(centered,norms,out=np.zeros_like(centered),where=norms>0)
    weights = projection_weights(positions,step)
    omega = 2*np.pi*bins/(n*step)
    projected = centered@(np.exp(1j*(positions-positions[0])[:,None]*omega)*weights[:,None])
    power = np.mean(np.abs(projected)**2,axis=0)
    peak = int(np.argmax(power))
    # 只扩展与主谱峰连通的源谱；外围背景防止积分泄漏把整段Nyquist带都选入。
    outside = np.r_[power[:max(1,peak//2)],power[min(len(power)-1,(peak+len(power))//2):]]
    threshold = max(power[peak]*SOURCE_POWER_FLOOR,float(np.median(outside))*BACKGROUND_FACTOR)
    low,high = peak,peak
    while low > 0 and power[low-1] > threshold:
        low -= 1
    while high < len(bins)-1 and power[high+1] > threshold:
        high += 1
    # 额外源谱余量避免在观测阈值处硬截断包络，同时至少覆盖用户拟合窗口。
    margin = max(fit_radius+1,int(np.ceil((high-low+1)/2)))
    low,high = max(0,low-margin),min(len(bins)-1,high+margin)
    return bins[low:high+1]
