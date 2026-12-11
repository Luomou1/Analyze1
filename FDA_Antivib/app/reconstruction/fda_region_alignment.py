"""模式4抗噪连接后的区域间周期对齐，Analysis.Core 0x20DD20。"""
import numpy as np
from numpy.typing import NDArray

from app.reconstruction.spectrum import FloatArray


def align_regions(values: FloatArray, labels: NDArray[np.int64], period: float) -> FloatArray:
    """按区域面积从大到小，累计二次面六参数和当前区域的周期偏移参数。"""
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    result = values.copy()
    if len(ids) < 2:
        return result
    sequence = ids[np.argsort(-counts, kind='stable')]
    y, x = np.indices(values.shape, dtype=float)
    x -= (values.shape[1]-1)//2; y -= (values.shape[0]-1)//2
    normal = np.zeros((7, 7)); target = np.zeros(7)
    for index, region in enumerate(sequence):
        selected = labels == region
        xx = x[selected]; yy = y[selected]
        basis = np.column_stack((np.ones(len(xx)), xx, yy, xx*xx, xx*yy, yy*yy, np.ones(len(xx))))
        # 前六维保留此前已对齐区域的统计；第七维仅表示这一次的新区域。
        normal[6, :] = 0.; normal[:, 6] = 0.; target[6] = 0.
        normal += basis.T@basis; target += basis.T@result[selected]
        if index:
            coefficients = np.linalg.solve(normal, target)
            offset = np.floor(coefficients[6]/period+.5)*period
            result[selected] -= offset
            target[:6] -= offset*normal[:6, 6]
    return result
