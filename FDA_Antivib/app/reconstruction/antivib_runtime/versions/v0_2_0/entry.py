"""发布时冻结的统计模型入口；由统一API提供原版热启动，不改变原版路径。"""
from dataclasses import dataclass

import numpy as np

from app.reconstruction.high2g import reconstruct_high2g
from app.reconstruction.antivib_runtime.versions.v0_2_0.candidate import improve
from app.reconstruction.antivib_runtime.versions.v0_2_0.as_backend import frontend


@dataclass(frozen=True,slots=True)
class VersionResult:
    height_um: np.ndarray
    positions_um: np.ndarray
    coefficients: np.ndarray
    background: np.ndarray
    noise_intercept: float
    noise_slope: float


def compute(cube,step,training,kernel,original,*,kind,backend,start=0.):
    raw = cube.reshape(-1,cube.shape[-1]).astype(float)
    f = improve(raw,step,training,kernel,original.recovered.positions,original.recovered.heights,
                original.coefficients,kind=kind)
    if backend=='independent_time_domain':
        valid = ((raw.max(axis=1)<4095)&(raw.std(axis=1)>80)&(f.heights>.5)&
                 (f.heights<(raw.shape[1]-1)*step-.5))
        height = np.where(valid,f.heights,np.nan).reshape(cube.shape[:2])
    elif backend=='gfda1_svd_high2g':
        front = frontend(cube-f.background[None,None,:],f.positions,step,f.law,
                         f.prediction_raw.reshape(cube.shape),sensor_cube=cube)
        height = reconstruct_high2g(front)[0]
    else:
        raise ValueError('未知统计版本后端')
    return VersionResult(height+start,f.positions+start,f.coefficients,f.background,f.law.intercept,f.law.slope)
