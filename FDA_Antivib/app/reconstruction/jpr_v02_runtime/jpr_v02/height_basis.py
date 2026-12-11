"""按高度的一阶敏感方向降维共同相位；允许高频，不施加空间高度平滑。"""
from __future__ import annotations
import numpy as np
from jpr_v02.model import temporal_basis


def influence(z: np.ndarray,heights: np.ndarray,carrier: float,width: float) -> np.ndarray:
    """H_p=(j_h^T J_phi)/(j_h^T j_h)，逐点先剖除[背景,趋势,幅值]。"""
    d=z-heights[:,None];angle=carrier*d;envelope=np.exp(-.5*(d/width)**2)
    value=envelope*np.cos(angle)
    j=envelope*(d/width**2*np.cos(angle)+carrier*np.sin(angle))
    phi=-envelope*np.sin(angle);time=np.linspace(-1,1,len(z))
    rows=[]
    for p in range(len(heights)):
        design=np.column_stack([np.ones(len(z)),time,value[p]])
        q,_=np.linalg.qr(design,mode='reduced');height_j=j[p]-q@(q.T@j[p]);info=height_j@height_j
        if info<=1e-12:continue
        rows.append(height_j*phi[p]/info)
    if len(rows)<32:raise ValueError('高度敏感子空间的有效训练包不足32')
    return np.vstack(rows)


def build(z: np.ndarray,active: np.ndarray,heights: np.ndarray,carrier: float,width: float,rank: int):
    """训练包粗高度定义参考核，SVD取影响高度的前K方向；不读取真实形貌。"""
    h=influence(z,heights,carrier,width);gauge=temporal_basis(z,active,None)
    projected=h@gauge;_,singular,right=np.linalg.svd(projected,full_matrices=False)
    cutoff=1e-10*max(float(np.linalg.norm(h[:,active])),np.finfo(float).tiny)
    available=int((singular>cutoff).sum());actual=min(rank,available)
    if actual==0:raise ValueError('高度敏感相位方向不可辨，拒绝归一化舍入误差')
    basis=gauge@right[:actual].T
    return basis,{'basis':'carrier-envelope height-influence SVD','requested_rank':rank,'actual_rank':actual,
        'numerical_available_rank':available,'retained_linear_height_sensitivity_energy_fraction':float(np.sum(singular[:actual]**2)/np.sum(singular**2)),
        'singular_values':singular.tolist(),'known_height_or_plane_used':False,
        'basis_from_training_envelope_coarse_heights_only':True,'nonlinear_error_bound_certified':False}
