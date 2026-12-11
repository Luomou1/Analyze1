"""在残余级次跳变处复核所有不同的谱初值。只允许目标像素的留出计数改变其高度。"""
import numpy as np
from scipy.ndimage import median_filter

from .order_spectrum import _heldout_loss, make_inverse, spectral_seeds
from .waveform import build_template, refine_height
from .group_orders import _distances


def _prediction(raw,x,y,seed,clock,tpl,cycle):
    frames=raw.shape[1]
    losses=np.full(raw.shape,np.inf)
    for fold in range(3):
        train=np.arange(frames)%3!=fold
        h=refine_height(raw[:,train],clock.axis[train],
                        clock.tilt[:,train],x,y,seed,tpl)
        valid=np.isfinite(h)&(abs(h-seed)<cycle/2)
        if valid.any():
            part=_heldout_loss(raw[valid],clock.axis,clock.tilt,
                               x[valid],y[valid],h[valid],train,tpl)
            losses[np.ix_(valid,~train)]=part
    return losses


def review(cube,clock,step,height):
    nr,nc,n=cube.shape
    cycle=2*np.pi/np.average(clock.frequency,weights=abs(clock.source))
    # 邻域只确定哪些像素值得复核。所有预测候选均由目标像素自己的光谱给出。
    r,c=np.where(abs(height-median_filter(height,size=5,mode='nearest'))>.48*cycle)
    stats=dict(flagged=len(r),multiple_orders=0,changed=0,group_supported=0)
    if not len(r):
        return height,stats
    out=height.copy()
    tpl=build_template(clock.frequency,clock.source,n*step)
    inv=make_inverse(clock.axis,clock.frequency,clock.tilt)
    block_count=max(2,int(n*step/cycle))
    blocks=np.array_split(np.arange(n),block_count)
    for lo in range(0,len(r),32):
        rr,cc=r[lo:lo+32],c[lo:lo+32]
        x,y=2*cc/(nc-1)-1,2*rr/(nr-1)-1
        v=cube[rr,cc].astype(float)
        old=height[rr,cc]
        candidates=spectral_seeds(v,clock,tpl,inv,x,y)
        indices,seeds=[],[]
        for p in range(len(v)):
            seen={0}
            alternatives=[]
            for seed in candidates[p]:
                if not np.isfinite(seed):continue
                order=int(np.rint((seed-old[p])/cycle))
                if order not in seen:
                    seen.add(order);alternatives.append(seed)
            if alternatives:
                indices.extend([p]*(1+len(alternatives)))
                seeds.extend([old[p],*alternatives])
                stats['multiple_orders']+=1
        if not indices:
            continue
        ids=np.asarray(indices);seeds=np.asarray(seeds)
        pieces=[]
        for j in range(0,len(ids),24):
            idx=ids[j:j+24]
            pieces.append(_prediction(v[idx],x[idx],y[idx],seeds[j:j+24],clock,tpl,cycle))
        costs=np.concatenate(pieces)
        final=refine_height(v[ids],clock.axis,clock.tilt,
                            x[ids],y[ids],seeds,tpl)
        def block_error(delta):
            local=np.array([delta[b].mean() for b in blocks])
            return local.std(ddof=1)/np.sqrt(len(local))
        for p in np.unique(ids):
            choices=np.flatnonzero(ids==p)
            ok=np.isfinite(costs[choices]).all(1)&np.isfinite(final[choices])&(abs(final[choices]-seeds[choices])<cycle/2)
            if not ok[0] or ok.sum()<2:
                continue
            choices=choices[ok]
            path=clock.axis+x[p]*clock.tilt[0]+y[p]*clock.tilt[1]
            group_scores=np.stack([_distances(v[p:p+1],path[None,:],final[choices][None,:],tpl,
                                  max(.5,cycle/(4*step)),np.arange(n)%2==fold)[0] for fold in (0,1)])
            origin=choices[0]
            # 奇偶曝光均支持且留帧计数偏差未显著上升，才接受另一条纹级次。
            group_winners=np.flatnonzero((group_scores<group_scores[:,0:1]).all(0))
            group_choice=None
            for option in group_winners[np.argsort(group_scores.mean(0)[group_winners])]:
                trial=choices[option]
                penalty=costs[trial]-costs[origin]
                if penalty.mean()<=1.645*block_error(penalty):
                    group_choice=trial
                    break
            if group_choice is not None:
                out[rr[p],cc[p]]=final[group_choice]
                stats['group_supported']+=1
                stats['changed']+=1
    return out,stats
