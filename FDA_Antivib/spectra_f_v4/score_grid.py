"""留帧预测的格点初值。按曝光余数累计线性拟合的充分统计量，三折共用一次波形读取。"""
import numpy as np
from numba import njit


@njit(nogil=True)
def _seeds(raw,positions,values,period,spacing,grid_step):
    pcount,n=raw.shape
    size=2*n
    bins=len(values)-1
    stride=grid_step/spacing
    integer=int(round(stride))
    commensurate=integer*size==bins
    seeds=np.empty((3,pcount))
    uncertain=np.zeros((3,pcount),np.bool_)
    for p in range(pcount):
        # 每个高度格点只需 Σwf、Σwf²、Σwyf。合并另外两个曝光余数组后，
        # 中心化协方差消去像素的静态背景，模板方差消去其反射幅度。
        sf=np.zeros((3,size));sq=np.zeros((3,size));syf=np.zeros((3,size))
        weights=np.zeros(3);y_sum=np.zeros(3)
        base=np.mean(raw[p])
        for j in range(n):
            fold=j%3
            signal=raw[p,j]-base
            weights[fold]+=1
            y_sum[fold]+=signal
            start=(positions[p,j]%period)/spacing
            index=min(int(start),bins-1)
            frac=start-index
            for k in range(size):
                if not commensurate:
                    u=start-k*stride
                    if u<0:u+=bins
                    index=min(int(u),bins-1)
                    frac=u-index
                f=values[index]+frac*(values[index+1]-values[index])
                sf[fold,k]+=f
                sq[fold,k]+=f*f
                syf[fold,k]+=signal*f
                if commensurate:
                    # 扫描高度每前进一步，查表格点恰好平移整数项，插值小数保持不变。
                    index-=integer
                    if index<0:index+=bins
        for omit in range(3):
            a,b=(omit+1)%3,(omit+2)%3
            sw=weights[a]+weights[b]
            mean=(y_sum[a]+y_sum[b])/sw
            best=second=-1.
            win=0
            for k in range(size):
                sm=sf[a,k]+sf[b,k]
                covariance=syf[a,k]+syf[b,k]-mean*sm
                energy=sq[a,k]+sq[b,k]-sm*sm/sw
                criterion=max(0.,covariance)**2/max(1e-24,energy)
                if criterion>best:
                    second,best,win=best,criterion,k
                elif criterion>second:
                    second=criterion
            seeds[omit,p]=win*grid_step
            uncertain[omit,p]=best-second<1e-10*max(1.,best)
    return seeds,uncertain


def threefold_seeds(raw,positions,template,grid_step):
    seeds,uncertain=_seeds(raw,positions,template.values[:,0],
                            template.period,template.spacing,grid_step)
    # 仅当两个峰的差已接近浮点求和误差时，以直接中心化的原式确定同一个格点。
    grid=np.arange(2*raw.shape[1])*grid_step
    for fold,p in zip(*np.nonzero(uncertain)):
        train=np.arange(raw.shape[1])%3!=fold
        signal=raw[p,train]
        centered=signal-signal.mean()
        pos=((positions[p,train,None]-grid)%template.period)/template.spacing
        ix=pos.astype(int).clip(0,len(template.values)-2)
        wave=template.values[ix,0]+(pos-ix)*(template.values[ix+1,0]-template.values[ix,0])
        wave-=wave.mean(axis=0)
        score=np.maximum(centered@wave,0)**2/np.maximum((wave**2).sum(axis=0),1e-24)
        seeds[fold,p]=grid[score.argmax()]
    return seeds
