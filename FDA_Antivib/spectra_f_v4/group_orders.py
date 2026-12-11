"""在条纹级次有分歧时，用该像素的包络能量在两组曝光上的位置复核。"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from .order_spectrum import make_inverse, spectral_seeds
from .waveform import build_template, refine_height


def _distances(raw, path, heights, table, sigma, train):
    """逐候选在原采样时刻生成条纹，再比较累积能量；非等步长、倒退和边界一起复现。"""
    v = raw[:,train]
    tail = np.c_[v[:,:6],v[:,-6:]]
    dc = np.median(tail,axis=1,keepdims=True)
    noise = np.median((tail-dc)**2,axis=1,keepdims=True)/.45493642
    observed = np.maximum(gaussian_filter1d((v-dc)**2,sigma,axis=1)-noise,0)
    energy = observed.sum(1)
    cdf = np.cumsum(observed,axis=1)/np.maximum(energy[:,None],1e-15)
    losses = np.full(heights.shape,np.inf)
    for i in range(heights.shape[1]):
        valid = (energy>0) & np.isfinite(heights[:,i])
        if not valid.any():
            continue
        pos = ((path[valid][:,train]-heights[valid,i,None]) % table.period)/table.spacing
        ix = np.minimum(pos.astype(np.intp),len(table.values)-2)
        f = table.values[ix,0]+(pos-ix)*(table.values[ix+1,0]-table.values[ix,0])
        modeled = gaussian_filter1d(f*f,sigma,axis=1)
        predicted = np.cumsum(modeled,axis=1)/modeled.sum(1,keepdims=True)
        losses[valid,i] = np.mean((cdf[valid]-predicted)**2,axis=1)
    return losses


def resolve(cube, clock, step, height, ambiguous):
    nr,nc,n=cube.shape
    q=clock.frequency
    cycle=2*np.pi/np.average(q,weights=abs(clock.source))
    # 空间偏差仅触发复核；级次判决只看目标像素自身的实测条纹。
    active=abs(height-median_filter(height,size=5,mode='nearest'))>.48*cycle
    active |= ambiguous
    rows,cols=np.where(active)
    output=height.copy()
    if not len(rows):
        return output,dict(audited=0,disagreed=0,changed=0)
    tpl=build_template(q,clock.source,n*step)
    inv=make_inverse(clock.axis,q,clock.tilt)
    total=changed=0
    for lo in range(0,len(rows),256):
        r,c=rows[lo:lo+256],cols[lo:lo+256]
        x,y=2*c/(nc-1)-1,2*r/(nr-1)-1
        raw=cube[r,c].astype(float)
        candidates=spectral_seeds(raw,clock,tpl,inv,x,y)
        # 相邻频点的相位斜率定位群延迟。初值和全程原光强相关峰有整周期分歧才比较。
        old=height[r,c]
        different=abs(candidates[:,0]-old)>.48*cycle
        if not different.any():
            continue
        total+=int(different.sum())
        r,c,x,y,raw,old=[a[different] for a in (r,c,x,y,raw,old)]
        alt=refine_height(raw,clock.axis,clock.tilt,x,y,
                          candidates[different,0],tpl)
        pair=np.column_stack((old,alt))
        pos=clock.axis+x[:,None]*clock.tilt[0]+y[:,None]*clock.tilt[1]
        agree=np.isfinite(alt)
        for fold in range(2):
            distances=_distances(raw,pos,pair,tpl,max(.5,cycle/(4*step)),np.arange(n)%2==fold)
            agree &= distances[:,1]<distances[:,0]
        output[r[agree],c[agree]]=alt[agree]
        changed+=int(agree.sum())
    return output,dict(audited=len(rows),disagreed=total,changed=changed)
