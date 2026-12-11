"""异方差权重下的共享响应与公共扫描增量，不使用GFDA后端。"""
import numpy as np

from app.reconstruction.antivib_runtime.versions.v0_2_0.pixel import profile,refine


def learn_source(raw,z,h,kernel,q,law,background):
    normal,rhs = np.zeros((len(q),len(q))),np.zeros(len(q))
    wave = kernel.waveform(q)
    time = np.column_stack((np.ones(len(z)),np.linspace(-1,1,len(z))))
    for begin in range(0,len(raw),128):
        y,local_h = raw[begin:begin+128],h[begin:begin+128]
        f = profile(y,z,local_h,wave,law,background)
        root = f.sqrt_weight
        bg_q,_ = np.linalg.qr(time[None,:,:]*root[:,:,None],mode='reduced')
        fields = kernel.fields(z[None,:]-local_h[:,None])*f.amplitude[:,None,None]*root[:,:,None]
        fields -= np.einsum('pti,pik->ptk',bg_q,np.einsum('pti,ptk->pik',bg_q,fields))
        target = y*root
        target -= np.einsum('pti,pi->pt',bg_q,np.einsum('pti,pt->pi',bg_q,target))
        rms = np.sqrt(np.mean(f.residual**2,axis=1))
        weights = np.minimum(1.,np.median(rms)/np.maximum(rms,1e-12))**2
        normal += np.einsum('pti,ptj,p->ij',fields,fields,weights,optimize=True)
        rhs += np.einsum('pti,pt,p->i',fields,target,weights,optimize=True)
    prior = np.r_[np.ones(kernel.count),np.zeros(kernel.count)]
    ridge = np.trace(normal)/len(q)*.001
    return np.linalg.solve(normal+ridge*np.eye(len(q)),rhs+ridge*prior)


def fit_motion(raw,step,z,h,wave,law,background,training,iterations=3):
    n = len(z)
    gauge,_ = np.linalg.qr(np.column_stack((np.ones(n),np.linspace(-1,1,n))),mode='reduced')
    projector = np.eye(n)-gauge@gauge.T
    for _ in range(iterations):
        h = refine(raw,z,h,wave,law,background,iterations=3)
        f = profile(raw[training],z,h[training],wave,law,background)
        rms = np.sqrt(np.mean(f.residual**2,axis=1))
        weights = np.minimum(1.,np.median(rms)/np.maximum(rms,1e-12))**2
        nuisance_q,_ = np.linalg.qr(f.nuisance,mode='reduced')
        derivative = f.derivative*f.sqrt_weight
        reduced = derivative[:,:,None]*nuisance_q
        normal = np.diag(np.sum(weights[:,None]*derivative**2,axis=0))
        matrix = (reduced*np.sqrt(weights)[:,None,None]).transpose(1,0,2).reshape(n,-1)
        normal -= matrix@matrix.T
        residual = f.residual-np.einsum('pti,pi->pt',nuisance_q,np.einsum('pti,pt->pi',nuisance_q,f.residual))
        rhs = np.sum(weights[:,None]*derivative*residual,axis=0)
        projected = projector@normal@projector
        values,vectors = np.linalg.eigh((projected+projected.T)/2)
        keep = values>max(values[-1]*1e-5,1e-8)
        if not keep.any():
            raise ValueError('异方差运动参数在训练像素中不可观测')
        delta = projector@(vectors[:,keep]@((vectors[:,keep].T@(projector@rhs))/(values[keep]+.002*values[-1])))
        delta *= min(1.,.02/max(abs(delta).max(),1e-20))
        before = float(np.mean(weights*f.loss))
        accepted = False
        for alpha in (1.,.5,.25,.125):
            proposed = z+alpha*delta
            if abs(proposed-np.arange(n)*step).max()>.12:
                continue
            trial_h = refine(raw[training],proposed,h[training],wave,law,background,iterations=3)
            after = float(np.mean(weights*profile(raw[training],proposed,trial_h,wave,law,background).loss))
            if after<before*(1-1e-8):
                z = proposed
                h = refine(raw,z,h,wave,law,background,iterations=3)
                accepted = True
                break
        if not accepted:
            break
    return z,h
