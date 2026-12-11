"""仅供候选探索：从冻结旧解继续识别响应/公共光度，旧解不被覆盖。"""
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from app.reconstruction.lg_core.model import Kernel
from app.reconstruction.antivib_runtime.adaptive import learn_response
from app.reconstruction.antivib_runtime.timedomain import TimeFit,fit,profile,recover


@dataclass(frozen=True,slots=True)
class Candidate:
    recovered: TimeFit
    wave: CubicSpline
    coefficients: np.ndarray
    background: np.ndarray


def shared_background(residual: np.ndarray,training: np.ndarray) -> np.ndarray:
    """训练块残差的逐帧中位数；去掉已由逐像素背景解释的仿射分量。"""
    correction = np.median(residual[training],axis=0)
    design = np.column_stack((np.ones(residual.shape[1]),np.linspace(-1,1,residual.shape[1])))
    q,_ = np.linalg.qr(design,mode='reduced')
    return correction-q@(q.T@correction)


def improve(raw: np.ndarray,step: float,training: np.ndarray,kernel: Kernel,
            seed_positions: np.ndarray,seed_heights: np.ndarray,
            cycles: int = 3,photometric: bool = False) -> Candidate:
    """共享参数只读训练块，逐像素高度独立；不读取形貌/真值评价。"""
    z = seed_positions.copy()
    h = seed_heights.copy()
    coefficients = np.r_[np.ones(kernel.count),np.zeros(kernel.count)]
    background = np.zeros(raw.shape[1])
    for _ in range(cycles):
        centered = raw-background[None,:]
        coefficients = learn_response(centered[training],z,h[training],kernel,coefficients)
        wave = kernel.waveform(coefficients)
        recovered = fit(centered,step,wave,iterations=5,training=training,
                        seed=z,initial=h,rebranch=False)
        z,h = recovered.positions,recovered.heights
        if photometric:
            residual = raw-profile(centered,z,h,wave)[0]
            background = shared_background(residual,training)
    final = recover(raw-background[None,:],z,h,wave,recovered.losses,recovered.rank)
    return Candidate(final,wave,coefficients,background)
