"""完整扫描raw目标的全部粗局部极小搜索；仅编译计算，不缓存文件。"""
from __future__ import annotations
import math
import numpy as np
from numba import njit, prange


@njit(cache=False)
def moments(y, time, tt, norm_y, z, h, q, origin, phase, coefficients, width):
    """剖面背景/幅值的代价、梯度及投影信息，等价于原始counts OLS。"""
    m=len(z);v0=0.;vt=0.;vv=0.;vy=0.;d0=0.;dt=0.;dd=0.;dv=0.;dy=0.
    for j in range(m):
        d=z[j]-h;u=min(1.,max(-1.,d/3));angle=q*(d+origin)+phase[j];slope=q
        power=u
        for k in range(len(coefficients)):
            angle+=coefficients[k]*power
            if abs(d)<3:slope+=coefficients[k]*(k+1)*(u**k)/3
            power*=u
        envelope=math.exp(-.5*(d/width)**2)
        v=envelope*math.cos(angle)
        derivative=envelope*(d/width**2*math.cos(angle)+slope*math.sin(angle))
        v0+=v;vt+=v*time[j];vv+=v*v;vy+=v*y[j]
        d0+=derivative;dt+=derivative*time[j];dd+=derivative**2
        dv+=derivative*v;dy+=derivative*y[j]
    variance=vv-v0*v0/m-vt*vt/tt
    if variance<=1e-12 or vy<=0:return math.inf,0.,0.
    amplitude=vy/variance
    cross=dv-d0*v0/m-dt*vt/tt
    cost=max(0.,norm_y-vy*amplitude)/m
    score=amplitude*(dy-amplitude*cross)
    info=max(0.,amplitude**2*(dd-d0*d0/m-dt*dt/tt-cross*cross/variance))
    return cost,score,info


@njit(cache=False,parallel=True)
def global_fit(raw,z,eligible,q,origin,phase,coefficients,width,iterations=30):
    """各像素独立全域网格+全部有限粗极小精化；不保证连续全局最优。"""
    p,m=raw.shape;period=2*np.pi/q;time=np.linspace(-1.,1.,m);tt=np.sum(time*time)
    count=int(np.ceil((z[-1]-z[0])/(period/4)))+1;grid=np.linspace(z[0],z[-1],count)
    heights=np.full(p,np.nan);valid=np.zeros(p,np.bool_);rms=np.full(p,np.nan)
    minima_count=np.zeros(p,np.int64);stationary=np.zeros(p,np.bool_)
    for i in prange(p):
        if not eligible[i]:continue
        mean=np.mean(raw[i]);trend=np.sum(raw[i]*time)/tt
        y=raw[i]-mean-trend*time;norm_y=np.sum(y*y)
        costs=np.empty(count)
        for k in range(count):costs[k]=moments(y,time,tt,norm_y,z,grid[k],q,origin,phase,coefficients,width)[0]
        best_cost=math.inf;best_h=0.;best_stationary=False
        for k in range(count):
            if not np.isfinite(costs[k]):continue
            if k>0 and costs[k]>costs[k-1]:continue
            if k<count-1 and costs[k]>costs[k+1]:continue
            minima_count[i]+=1;h=grid[k]
            for _ in range(iterations):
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
            if cost<best_cost:
                best_cost=cost;best_h=h;best_stationary=converged
        if np.isfinite(best_cost):
            stationary[i]=best_stationary;rms[i]=math.sqrt(best_cost)
            valid[i]=best_stationary and z[0]<best_h<z[-1]
            if valid[i]:heights[i]=best_h
    return heights,valid,rms,minima_count,stationary
