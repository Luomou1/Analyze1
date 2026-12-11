"""光强相关噪声的逐像素独立剖面；背景、线性趋势与幅值以IRLS消元。"""
from dataclasses import dataclass

import numpy as np

from app.reconstruction.antivib_runtime.timedomain import profile as initial_profile,recover as initial_recover


@dataclass(frozen=True,slots=True)
class Profile:
    prediction: np.ndarray
    derivative: np.ndarray
    jacobian: np.ndarray
    sqrt_weight: np.ndarray
    residual: np.ndarray
    amplitude: np.ndarray
    nuisance: np.ndarray
    loss: np.ndarray


def profile(raw,z,h,wave,law,background=None,frames=None):
    active = np.ones(len(z),dtype=bool) if frames is None else frames
    background = np.zeros_like(raw) if background is None else np.broadcast_to(background,raw.shape)
    t = np.linspace(-1,1,len(z))
    distance = z[None,:]-h[:,None]
    fringe = wave(distance)
    if not np.isfinite(fringe).all():
        raise ValueError('加权剖面距离超出源模型支持')
    design = np.stack((np.ones_like(fringe),np.broadcast_to(t,fringe.shape),fringe),axis=2)
    prediction = initial_profile(raw,z,h,wave,active)[0]
    for _ in range(3):
        sqrt_weight = 1/np.sqrt(law.variance(prediction+background))
        weighted_design = design[:,active]*sqrt_weight[:,active,None]
        q,r = np.linalg.qr(weighted_design,mode='reduced')
        rhs = np.einsum('pti,pt->pi',q,raw[:,active]*sqrt_weight[:,active])
        coefficients = np.linalg.solve(r,rhs[:,:,None])[:,:,0]
        prediction = np.einsum('pti,pi->pt',design,coefficients)
    sqrt_weight = 1/np.sqrt(law.variance(prediction+background))
    q,_ = np.linalg.qr(design[:,active]*sqrt_weight[:,active,None],mode='reduced')
    derivative = coefficients[:,2,None]*wave(distance,1)
    jacobian = -derivative[:,active]*sqrt_weight[:,active]
    jacobian -= np.einsum('pti,pi->pt',q,np.einsum('pti,pt->pi',q,jacobian))
    residual = (raw-prediction)[:,active]*sqrt_weight[:,active]
    nuisance = np.concatenate((design,derivative[:,:,None]),axis=2)*sqrt_weight[:,:,None]
    loss = np.sum(law.deviance(raw+background,prediction+background)[:,active],axis=1)
    return Profile(prediction,derivative,jacobian,sqrt_weight,residual,coefficients[:,2],nuisance,loss)


def refine(raw,z,initial,wave,law,background=None,frames=None,iterations=5):
    h = initial.copy()
    for _ in range(iterations):
        f = profile(raw,z,h,wave,law,background,frames)
        information = np.sum(f.jacobian**2,axis=1)
        delta = np.divide(np.sum(f.jacobian*f.residual,axis=1),information,
                          out=np.zeros(len(raw)),where=information>1e-12)
        delta = np.clip(delta,-.025,.025)
        pending = np.ones(len(raw),dtype=bool)
        for alpha in (1.,.5,.25,.125):
            proposal = np.clip(h+alpha*delta,z.min(),z.max())
            loss = profile(raw,z,proposal,wave,law,background,frames).loss
            accept = pending&(loss<f.loss)
            h[accept] = proposal[accept]
            pending[accept] = False
            if not pending.any():
                break
        if abs(delta).max()<1e-7:
            break
    return h


def recover(raw,z,initial,wave,law,background=None):
    unweighted = initial_recover(raw,z,initial,wave).heights
    first = refine(raw,z,initial,wave,law,background)
    second = refine(raw,z,unweighted,wave,law,background)
    first_loss = profile(raw,z,first,wave,law,background).loss
    second_loss = profile(raw,z,second,wave,law,background).loss
    return np.where(second_loss<first_loss,second,first)
