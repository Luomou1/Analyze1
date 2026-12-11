"""从未用于校准的原生点上留帧预测；训练高度与光度均仅用当折训练帧。"""
import numpy as np
from .waveform import build_template, refine_height
from .order_spectrum import _heldout_loss
from .score_grid import threefold_seeds


def prediction_score(cube,clock,step,*,return_pixels=False,witness=False):
    h,w,n=cube.shape
    row,col=(np.mgrid[14:h:64,15:w:64] if witness else np.mgrid[10:h:64,11:w:64])
    keep=~(((row-8)%9==0)&((col-5)%9==0))
    row,col=row[keep],col[keep]
    row,col=row.ravel(),col.ravel()
    x,y=2*col/(w-1)-1,2*row/(h-1)-1
    raw=cube[row,col].astype(float)
    if not len(raw):
        stats=dict(pixel_count=0,valid_pixels=0,mean_deviance=None,median_deviance=None)
        return (stats,np.empty(0)) if return_pixels else stats
    t=build_template(clock.frequency,clock.source,n*step)
    positions=clock.axis+x[:,None]*clock.tilt[0]+y[:,None]*clock.tilt[1]
    losses=[]
    proposed=threefold_seeds(raw,positions,t,step/2)
    for fold in range(3):
        train=np.arange(n)%3!=fold
        train_raw=raw[:,train]
        seeds=proposed[fold]
        fit=refine_height(train_raw,clock.axis[train],clock.tilt[:,train],
                          x,y,np.asarray(seeds),t)
        chunks=[]
        for i in range(0,len(raw),24):
            ix=slice(i,i+24)
            chunks.append(_heldout_loss(raw[ix],clock.axis,clock.tilt,
                                        x[ix],y[ix],fit[ix],train,t))
        losses.append(np.concatenate(chunks,axis=0))
    all_loss=np.concatenate(losses,axis=1)
    valid=np.isfinite(all_loss).all(axis=1)
    sample_loss=np.mean(all_loss,axis=1)
    info=dict(pixel_count=len(raw),valid_pixels=int(valid.sum()),
              mean_deviance=float(np.mean(all_loss[valid])) if valid.any() else None,
              median_deviance=float(np.median(sample_loss[valid])) if valid.any() else None)
    return (info,sample_loss) if return_pixels else info
