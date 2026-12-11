"""预计算共同raw模板＋矩阵剖面；全部/前三/首个粗极小分别验证。"""
from __future__ import annotations
import math
from typing import Literal
import numpy as np
from numba import njit,prange
import jpr_v01
from raw_global_compiled import moments
from raw_signal_qualification import qualify


def coarse_profile(raw: np.ndarray,z: np.ndarray,grid: np.ndarray,context: dict,width: float) -> np.ndarray:
    """相同模板和[常数,趋势]剖面，GEMM只替代重复计算，不新增/重采样观测。"""
    d=z[None,:]-grid[:,None];u=np.clip(d/3,-1,1)
    angle=context['q']*(d+context['gauge'])+context['temporal_phase']
    for k,c in enumerate(context['source_coefficients']):angle+=c*u**(k+1)
    value=np.exp(-.5*(d/width)**2)*np.cos(angle)
    time=np.linspace(-1,1,len(z));tt=time@time
    value-=value.mean(axis=1,keepdims=True)+(value@time/tt)[:,None]*time
    target=raw-raw.mean(axis=1,keepdims=True)-(raw@time/tt)[:,None]*time
    power=np.sum(value*value,axis=1);cross=target@value.T
    cost=np.maximum(0.,np.sum(target*target,axis=1)[:,None]-cross*cross/np.maximum(power,1e-20))/len(z)
    cost[(cross<=0)|np.broadcast_to(power<=1e-12,cross.shape)]=np.inf
    return cost


@njit(cache=False,parallel=True)
def refine_candidates(raw,z,eligible,grid,costs,q,origin,phase,coefficients,width,limit):
    p,m=raw.shape;time=np.linspace(-1.,1.,m);tt=np.sum(time*time);period=2*np.pi/q
    heights=np.full(p,np.nan);valid=np.zeros(p,np.bool_);rms=np.full(p,np.nan)
    counts=np.zeros(p,np.int64);stationary=np.zeros(p,np.bool_)
    for i in prange(p):
        if not eligible[i]:continue
        possible=np.empty(len(grid),np.int64);number=0
        for k in range(len(grid)):
            if not np.isfinite(costs[i,k]):continue
            if k>0 and costs[i,k]>costs[i,k-1]:continue
            if k<len(grid)-1 and costs[i,k]>costs[i,k+1]:continue
            possible[number]=k;number+=1
        # all保持原网格顺序；top-k按粗成本选不同粗极小，绝非邻近三个格点。
        if limit>0:
            for a in range(min(limit,number)):
                best=a
                for b in range(a+1,number):
                    if costs[i,possible[b]]<costs[i,possible[best]]:best=b
                hold=possible[a];possible[a]=possible[best];possible[best]=hold
        count=number if limit==0 else min(number,limit);counts[i]=count
        mean=np.mean(raw[i]);trend=np.sum(raw[i]*time)/tt;y=raw[i]-mean-trend*time;norm_y=np.sum(y*y)
        best_cost=math.inf;best_height=0.;best_stationary=False
        for c in range(count):
            h=grid[possible[c]]
            for _ in range(30):
                before,score,info=moments(y,time,tt,norm_y,z,h,q,origin,phase,coefficients,width)
                if info<=1e-20:break
                update=min(period/8,max(-period/8,score/info))
                for _ in range(10):
                    candidate=min(z[-1],max(z[0],h+update))
                    trial=moments(y,time,tt,norm_y,z,candidate,q,origin,phase,coefficients,width)[0]
                    if trial<=before:break
                    update*=.5
                candidate=min(z[-1],max(z[0],h+update))
                trial=moments(y,time,tt,norm_y,z,candidate,q,origin,phase,coefficients,width)[0]
                if trial<=before:h=candidate
                if abs(update)<1e-7:break
            cost,score,info=moments(y,time,tt,norm_y,z,h,q,origin,phase,coefficients,width)
            converged=abs(score)<=1e-5*max(math.sqrt(info*cost*m),1e-20) or cost<1e-12
            if cost<best_cost:best_cost=cost;best_height=h;best_stationary=converged
        if np.isfinite(best_cost):
            stationary[i]=best_stationary;rms[i]=math.sqrt(best_cost)
            valid[i]=best_stationary and z[0]<best_height<z[-1]
            if valid[i]:heights[i]=best_height
    return heights,valid,rms,counts,stationary


def recover(raw: np.ndarray,step: float,context: dict,width: float,mode: Literal['all','top3','top1']='top3'):
    """分块只限空间内存；全部真实M用于目标，top-k不认证未搜索周期的全局最优。"""
    z=np.arange(raw.shape[1])*step;period=2*np.pi/context['q']
    grid=np.linspace(z[0],z[-1],int(np.ceil((z[-1]-z[0])/(period/4)))+1)
    limit={'all':0,'top3':3,'top1':1}[mode];height=np.full(len(raw),np.nan);valid=np.zeros(len(raw),bool)
    count=0;nonstationary=0;residuals=[];qualified=0
    for begin in range(0,len(raw),2048):
        end=min(begin+2048,len(raw));signal=np.ascontiguousarray(raw[begin:end],dtype=float)
        eligible,_=qualify(signal,step);qualified+=int(eligible.sum())
        costs=coarse_profile(signal,z,grid,context,width)
        h,v,rms,counts,stationary=refine_candidates(signal,z,eligible,grid,costs,context['q'],context['gauge'],
            np.ascontiguousarray(context['temporal_phase']),np.ascontiguousarray(context['source_coefficients']),width,limit)
        height[begin:end]=h;valid[begin:end]=v;count+=int(counts.sum())
        nonstationary+=int((eligible&~stationary).sum());residuals.extend(rms[v].tolist())
    return height,valid,{'search':mode,'coarse_grid_points':len(grid),'refined_coarse_minima_total':count,
        'raw_nonstationary_pixels':nonstationary,'qualified_pixels':qualified,
        'valid_residual_rms_median_counts':float(np.median(residuals)) if residuals else None,
        'continuous_global_minimum_certified':False,'unsearched_better_branch_absence_certified':False}
