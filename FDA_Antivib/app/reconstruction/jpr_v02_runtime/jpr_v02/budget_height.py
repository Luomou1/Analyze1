"""固定候选预算的矩阵化恢复，算法不按数据集名称切换。"""
from __future__ import annotations
import numpy as np
import jpr_v01
from raw_signal_qualification import qualify
from jpr_v02.fast_height import coarse_profile,refine_candidates


def recover(raw: np.ndarray,step: float,context: dict,width: float,limit: int=8):
    """0表示全部粗极小；正数表示统一top-k预算，没有未搜索分支的最优认证。"""
    if limit<0:raise ValueError('候选预算不能为负')
    z=np.arange(raw.shape[1])*step;period=2*np.pi/context['q']
    grid=np.linspace(z[0],z[-1],int(np.ceil((z[-1]-z[0])/(period/4)))+1)
    height=np.full(len(raw),np.nan);valid=np.zeros(len(raw),bool);qualified=0;count=0;nonstationary=0
    for begin in range(0,len(raw),2048):
        end=min(begin+2048,len(raw));signal=np.ascontiguousarray(raw[begin:end],dtype=float)
        eligible,_=qualify(signal,step);qualified+=int(eligible.sum())
        costs=coarse_profile(signal,z,grid,context,width)
        h,v,_,counts,stationary=refine_candidates(signal,z,eligible,grid,costs,context['q'],context['gauge'],
            np.ascontiguousarray(context['temporal_phase']),np.ascontiguousarray(context['source_coefficients']),width,limit)
        height[begin:end]=h;valid[begin:end]=v;count+=int(counts.sum());nonstationary+=int((eligible&~stationary).sum())
    return height,valid,{'coarse_candidate_budget':limit,'grid_points':len(grid),'refined_candidates_total':count,
        'qualified_pixels':qualified,'nonstationary_pixels':nonstationary,'continuous_global_optimum_certified':False,
        'unsearched_better_branch_absence_certified':False}
