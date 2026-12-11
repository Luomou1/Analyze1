"""实测波长谱与NA约束的共享复互谱；逐像素独立高度/DC/幅值。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .errors import LgError
from scipy.interpolate import BSpline,CubicSpline


@dataclass(frozen=True,slots=True)
class Kernel:
    spline: CubicSpline
    count: int

    def fields(self,distance):
        self.check(distance)
        return self.spline(distance)

    @staticmethod
    def check(distance):
        if not np.isfinite(distance).all() or np.min(distance)<-16 or np.max(distance)>16:
            raise LgError('光程差超出固定支持域，禁止外推')

    def waveform(self,q):
        if q.shape!=(2*self.count,) or not np.isfinite(q).all():
            raise LgError('互谱系数无效')
        return CubicSpline.construct_fast(self.spline.c@q,self.spline.x,extrapolate=False,axis=0)


def make_kernel(wavelength,intensity,na=.3,count=12):
    if (len(wavelength)<16 or len(intensity)!=len(wavelength) or count<4
            or np.any(np.diff(wavelength)<=0) or np.any(wavelength<=0)
            or not np.isfinite(wavelength).all() or not np.isfinite(intensity).all()
            or np.any(intensity<0) or np.sum(intensity)<=0 or not 0<=na<1):
        raise LgError('需要递增正波长、非负强度及有效NA')
    nodes,pupil=np.polynomial.legendre.leggauss(5)
    cosine=np.sqrt(1-(nodes+1)*na**2/2)
    power=(intensity*np.gradient(wavelength))[:,None]*pupil[None,:]/2
    power=power.ravel()/power.sum()
    omega=(4*np.pi*cosine[None,:]/(wavelength[:,None]/1000)).ravel()
    interior=np.linspace(omega.min(),omega.max(),count-2)[1:-1]
    knots=np.r_[np.repeat(omega.min(),4),interior,np.repeat(omega.max(),4)]
    spectral=BSpline.design_matrix(omega,knots,3).toarray()
    grid=np.linspace(-16,16,16001);fields=np.empty((len(grid),2*count))
    for start in range(0,len(grid),512):
        value=np.exp(1j*grid[start:start+512,None]*omega)@(power[:,None]*spectral)
        fields[start:start+len(value)]=np.column_stack((value.real,-value.imag))
    return Kernel(CubicSpline(grid,fields,axis=0,extrapolate=False),count)


@dataclass(frozen=True,slots=True)
class HeightFit:
    heights: np.ndarray
    offset: np.ndarray
    amplitude: np.ndarray
    prediction: np.ndarray
    rmse: np.ndarray


def evaluate(y,z,h,kernel,q,wave=None):
    distance=z[None,:]-h[:,None];kernel.check(distance)
    wave=kernel.waveform(q) if wave is None else wave
    f=wave(distance);derivative=wave(distance,1)
    centered=f-f.mean(axis=1,keepdims=True);target=y-y.mean(axis=1,keepdims=True)
    energy=np.sum(centered**2,axis=1)
    if np.any(energy<1e-12):raise LgError('调制度不足')
    amplitude=np.sum(centered*target,axis=1)/energy
    offset=y.mean(axis=1)-amplitude*f.mean(axis=1)
    prediction=offset[:,None]+amplitude[:,None]*f
    derivative-=derivative.mean(axis=1,keepdims=True)
    derivative-=centered*(np.sum(centered*derivative,axis=1)/energy)[:,None]
    return HeightFit(h.copy(),offset,amplitude,prediction,np.sqrt(np.mean((y-prediction)**2,axis=1))),-amplitude[:,None]*derivative


def refine_heights(y,z,initial,kernel,q,iterations=7):
    if y.ndim!=2 or y.shape!=(len(initial),len(z)) or not np.isfinite(y).all():
        raise LgError('逐像素强度与坐标不匹配')
    h=initial.copy();dc=np.empty(len(y));amplitude=dc.copy();rms=dc.copy()
    predictions=np.empty_like(y,dtype=float);wave=kernel.waveform(q)
    for start in range(0,len(y),128):
        end=min(start+128,len(y));raw=y[start:end];local=h[start:end].copy()
        current,j=evaluate(raw,z,local,kernel,q,wave)
        for _ in range(iterations):
            denominator=np.sum(j*j,axis=1)
            step=np.divide(np.sum(j*(raw-current.prediction),axis=1),denominator,
                out=np.zeros(len(raw)),where=denominator>1e-12)
            step=np.clip(step,-.01,.01);remaining=np.ones(len(raw),dtype=bool)
            for alpha in (1.,.5,.25,.125):
                if not remaining.any():break
                proposed=local+alpha*step;within=abs(proposed-initial[start:end])<=.05
                trial,_=evaluate(raw,z,np.where(within,proposed,local),kernel,q,wave)
                accept=remaining&within&(trial.rmse<current.rmse)
                local[accept]=proposed[accept];remaining[accept]=False
            previous=current.rmse;current,j=evaluate(raw,z,local,kernel,q,wave)
            if np.max(previous-current.rmse)<1e-8:break
        h[start:end]=local;dc[start:end]=current.offset;amplitude[start:end]=current.amplitude
        rms[start:end]=current.rmse;predictions[start:end]=current.prediction
    return HeightFit(h,dc,amplitude,predictions,rms)


def calibrate(y,z,initial,kernel,iterations=4):
    prior=np.r_[np.ones(kernel.count),np.zeros(kernel.count)];q=prior.copy();h=initial.copy();losses=[]
    for _ in range(iterations):
        normal=np.zeros((len(q),len(q)));rhs=np.zeros(len(q))
        for start in range(0,len(y),128):
            raw=y[start:start+128];fit,_=evaluate(raw,z,h[start:start+128],kernel,q)
            fields=kernel.fields(z[None,:]-h[start:start+128,None])
            fields-=fields.mean(axis=1,keepdims=True);fields*=fit.amplitude[:,None,None]
            normal+=np.einsum('ptk,ptl->kl',fields,fields,optimize=True)
            rhs+=np.einsum('ptk,pt->k',fields,raw-raw.mean(axis=1,keepdims=True),optimize=True)
        damping=np.trace(normal)/len(q)*1e-5
        q=np.linalg.solve(normal+damping*np.eye(len(q)),rhs+damping*prior)
        fit=refine_heights(y,z,h,kernel,q,iterations=3);h=fit.heights
        if np.max(abs(h-initial))>.05:raise LgError('标定离开初始相位分支信任域')
        losses.append(float(np.mean(fit.rmse**2)))
    return q,h,losses
