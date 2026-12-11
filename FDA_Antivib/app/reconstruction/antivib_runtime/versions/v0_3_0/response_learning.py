"""共享距离响应的紧支撑B样条校正；局部光度及高度经Schur消去。"""
import numpy as np
from scipy.interpolate import BSpline,CubicSpline
from scipy.sparse import coo_matrix,csr_matrix

from app.reconstruction.antivib_runtime.versions.v0_2_0.pixel import profile


def schur(fields,q,residual):
    p,n,local=q.shape
    rows=np.repeat(np.arange(p*n),local)
    columns=np.repeat(np.arange(p),n*local)*local+np.tile(np.arange(local),p*n)
    nuisance=csr_matrix((q.ravel(),(rows,columns)),shape=(p*n,p*local))
    cross=(fields.T@nuisance).toarray()
    normal=(fields.T@fields).toarray()-cross@cross.T
    projected=residual-np.einsum('pti,pi->pt',q,np.einsum('pti,pt->pi',q,residual))
    rhs=np.asarray(fields.T@projected.ravel()).ravel()
    return (normal+normal.T)/2,rhs


def learn(raw,z,h,wave,law,background,training,spacing=.05,ridge=.02):
    """仅训练像素学习源响应增量，端部系数固定0保持支撑边界连续。"""
    signal=raw[training]-background[None,:]
    heights=h[training]
    f=profile(signal,z,heights,wave,law,background)
    q,_=np.linalg.qr(f.nuisance,mode='reduced')
    distance=z[None,:]-heights[:,None]
    nodes=np.linspace(-4.,4.,round(8/spacing)+1)
    knots=np.r_[np.repeat(nodes[0],4),nodes[1:-1],np.repeat(nodes[-1],4)]
    flat=distance.ravel()
    indices=np.flatnonzero((flat>=-4)&(flat<=4))
    basis=BSpline.design_matrix(flat[indices],knots,3).tocsr()[:,4:-4].tocoo()
    weight=(f.amplitude[:,None]*f.sqrt_weight).ravel()
    row=indices[basis.row]
    fields=coo_matrix((basis.data*weight[row],(row,basis.col)),shape=(flat.size,basis.shape[1])).tocsr()
    normal,rhs=schur(fields,q,f.residual)
    size=len(rhs)
    rough=np.diff(np.eye(size),2,axis=0)
    scale=max(float(np.trace(normal)/size),1e-12)
    correction=np.linalg.solve(normal+ridge*scale*(np.eye(size)+rough.T@rough),rhs)
    full=np.r_[np.zeros(4),correction,np.zeros(4)]
    grid=wave.x
    values=np.zeros(len(grid))
    inside=(grid>=-4)&(grid<=4)
    values[inside]=BSpline(knots,full,3)(grid[inside])
    peak=abs(values).max()
    if peak>.15:
        values*=.15/peak; full*=.15/peak
    before=float(f.loss.mean())
    for alpha in (1.,.5,.25,.125):
        proposal=CubicSpline(grid,wave(grid)+alpha*values,extrapolate=False)
        after=float(profile(signal,z,heights,proposal,law,background).loss.mean())
        if after<before*(1-1e-10):
            return proposal,alpha*full
    return wave,np.zeros_like(full)
