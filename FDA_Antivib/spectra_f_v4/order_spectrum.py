"""竞争级次的频谱初值和留帧计数偏差。"""
from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from .waveform import FloatArray, Template


def make_inverse(axis: FloatArray, frequency: FloatArray,
                  tilt: FloatArray):
    """全列秩伪逆微分；秩改变时不可沿用，故预先检查奇异值。"""
    phase=axis[:,None]*frequency
    design=np.c_[np.ones(len(axis)),np.cos(phase),np.sin(phase)]
    derivative=np.c_[np.zeros(len(axis)),-np.sin(phase)*frequency,np.cos(phase)*frequency]
    u,s,vh=np.linalg.svd(design,full_matrices=False)
    if s[-1] <= s[0]/1e6:
        raise ArithmeticError('公共谱设计缺少固定列秩，无法使用伪逆微分')
    inverse=(vh.T/s)@u.T
    gram_inverse=inverse@inverse.T
    complement=np.eye(len(axis))-design@inverse
    perturbations=[]
    for component in tilt:
        change=component[:,None]*derivative
        perturbations.append(-inverse@change@inverse+gram_inverse@change.T@complement)
    return np.ascontiguousarray(np.concatenate((inverse,*perturbations)).T)


def spectral_seeds(raw, clock, template, inverse, x, y):
    """在该像素的局部频谱上取两种相位斜率和整包相关峰。"""
    axis=clock.axis
    q, source = template.frequency, template.source
    k = len(q)
    projected=(raw@inverse).reshape(len(raw),3,2*k+1)
    coefficient=projected[:,0]+x[:,None]*projected[:,1]+y[:,None]*projected[:,2]
    spectrum = coefficient[:,1:k+1] - 1j*coefficient[:,k+1:]
    phase_aligned = spectrum*np.exp(-1j*np.angle(source))
    matched = spectrum*source.conj()
    coarse0 = (-np.angle(np.sum(phase_aligned[:,1:]*phase_aligned[:,:-1].conj(),axis=1))
               / (q[1]-q[0])) % template.period
    coarse1 = (-np.angle(np.sum(matched[:,1:]*matched[:,:-1].conj(),axis=1))
               / (q[1]-q[0])) % template.period
    # FFT 计算整波包复互相关；零填充只提高相关坐标网格，不插值高度图。
    size = 1 << int(np.ceil(np.log2(max(512,2*len(axis)))))
    bins = np.rint(q*template.period/(2*np.pi)).astype(int)
    packed = np.zeros((len(raw),size),np.complex128)
    packed[:,bins] = matched
    energy = abs(np.fft.ifft(packed,axis=1))**2
    indices = energy.argmax(axis=1)
    p = np.arange(len(packed))
    left,center,right = energy[p,(indices-1)%size],energy[p,indices],energy[p,(indices+1)%size]
    denominator = left-2*center+right
    shift = np.divide(.5*(left-right),denominator,out=np.zeros(len(packed)),where=denominator!=0)
    coarse2 = (indices+np.clip(shift,-.5,.5))*template.period/size
    qmean = (abs(spectrum)*abs(source))@q / (abs(spectrum)*abs(source)).sum(axis=1)
    candidates = np.stack((coarse0,coarse1,coarse2),axis=1)
    for col in range(3):
        phase = np.angle(np.sum(matched*np.exp(1j*candidates[:,col,None]*q),axis=1))
        candidates[:,col] -= phase/qmean
    return candidates


def _heldout_loss(raw: FloatArray, axis: FloatArray,
                   tilt: FloatArray, x: FloatArray, y: FloatArray, heights: FloatArray,
                   train: NDArray[np.bool_], template: Template) -> FloatArray:
    """固定训练高度与光度参数后，计算未参与该拟合的帧的计数偏差。"""
    delay = axis[None,:]+x[:,None]*tilt[0]+y[:,None]*tilt[1]-heights[:,None]
    wave = np.real(np.exp(1j*delay[:,:,None]*template.frequency)@template.source)
    design = np.stack((np.ones_like(wave),wave),axis=-1)
    matrix = design[:,train]
    data = raw[:,train]
    weight = 1/np.maximum(raw[:,train].mean(axis=1)[:,None],1.)
    for _ in range(3):
        normal = np.einsum('pni,pn,pnj->pij',matrix,weight,matrix)
        rhs = np.einsum('pni,pn,pn->pi',matrix,weight,data)
        determinant=normal[:,0,0]*normal[:,1,1]-normal[:,0,1]**2
        nonsingular=determinant>1e-12*normal[:,0,0]*normal[:,1,1]
        denominator=np.where(nonsingular,determinant,np.nan)
        coefficient=np.c_[(normal[:,1,1]*rhs[:,0]-normal[:,0,1]*rhs[:,1])/denominator,
                          (normal[:,0,0]*rhs[:,1]-normal[:,0,1]*rhs[:,0])/denominator]
        prediction = np.einsum('pni,pi->pn',matrix,coefficient)
        weight = 1/np.maximum(prediction,1.)
    predicted = np.einsum('pni,pi->pn',design[:,~train],coefficient)
    actual = raw[:,~train]
    positive = np.maximum(predicted,1e-20)
    deviance = 2*(np.where(actual>0,actual*np.log(np.maximum(actual,1e-20)/positive),0)-actual+predicted)
    deviance[np.any(predicted<=0,axis=1)|~nonsingular|(coefficient[:,1]<=0)] = np.inf
    return deviance
