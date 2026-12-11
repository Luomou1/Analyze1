"""GFDA 的包络选点高度与相位参考高度，保留原厂粗细高度平面对齐关系。"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.gfda_phase import GfdaError

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ReferenceCoordinates:
    selection_um: FloatArray
    phase_um: FloatArray
    plane_um: FloatArray


def reference_coordinates(coarse: FloatArray, fine: FloatArray,
                          valid: NDArray[np.bool_]) -> ReferenceCoordinates:
    """仅调整参考组的包络位置；条纹拟合仍用恢复保存平面后的细高度。"""
    selected = valid & np.isfinite(coarse) & np.isfinite(fine)
    yy,xx = np.indices(fine.shape,dtype=float)
    design = np.column_stack((np.ones(selected.sum()),xx[selected],yy[selected]))
    if selected.sum() < 3:
        raise GfdaError('粗细高度参考点不足，不能对齐参考平面。')
    coefficients,_,rank,_ = np.linalg.lstsq(design,(fine-coarse)[selected],rcond=None)
    if rank < 3:
        raise GfdaError('粗细高度参考像素共线，不能对齐参考平面。')
    plane = coefficients[0]+coefficients[1]*xx+coefficients[2]*yy
    return ReferenceCoordinates(np.where(selected,fine-plane,np.nan),
                                np.where(selected,fine,np.nan),plane)
