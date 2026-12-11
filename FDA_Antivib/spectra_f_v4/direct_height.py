"""在非等距扫描坐标上扫描整个高度周期，以同一像素的原计数分辨竞争峰。"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit, set_num_threads
from scipy.fft import irfft, next_fast_len

from .waveform import build_template, refine_height
from .group_orders import resolve


@njit(nogil=True)
def _peaks(scores, energy, variances, frames, spacing):
    """用抛物线细化每个正相关局部峰；近峰数量由该像素的剩余噪声决定。"""
    pixels, size = scores.shape
    best = np.zeros(pixels)
    ids, alternatives = [], []
    for p in range(pixels):
        peaks, centers = [], []
        for k in range(size):
            a, b, c = scores[p, (k-1) % size], scores[p, k], scores[p, (k+1) % size]
            if b > 0 and b > a and b >= c:
                t = .5 * (a - c) / (a - 2*b + c)
                centers.append(((k + t) % size) * spacing)
                peaks.append((b + .25 * (c-a)*t)**2)
        if not peaks:
            best[p] = np.nan
            continue
        winner = np.argmax(np.asarray(peaks))
        best[p] = centers[winner]
        # 这里仅筛初值，阈值为多峰搜索的噪声尺度，并非阶高置信区间。
        noise = max(variances[p], (energy[p] - peaks[winner]) / max(1, frames-3))
        limit = 2 * np.log(100 * len(peaks)) * noise
        for i in range(len(peaks)):
            if i != winner and peaks[winner] - peaks[i] <= limit:
                ids.append(p)
                alternatives.append(centers[i])
    return best, np.asarray(ids, dtype=np.int64), np.asarray(alternatives, dtype=np.float64)


def _loss(raw, x, y, h, clock, table):
    """重新剖面化静态背景和反射幅度，比较各已精修级次的 Poisson 型计数偏差。"""
    out = np.full(len(raw), np.inf)
    valid = np.isfinite(h)
    if not valid.any():
        return out
    v = raw[valid]
    d = clock.axis + x[valid,None]*clock.tilt[0] + y[valid,None]*clock.tilt[1] - h[valid,None]
    pos = (d % table.period) / table.spacing
    ix = np.minimum(pos.astype(np.intp), len(table.values)-2)
    frac = pos - ix
    f = table.values[ix,0] + frac * (table.values[ix+1,0]-table.values[ix,0])
    weight = np.ones_like(v)
    for _ in range(6):
        total = weight.sum(1,keepdims=True)
        signal = (weight * v).sum(1,keepdims=True) / total
        centered = f - (weight * f).sum(1,keepdims=True) / total
        amp = (weight * centered * (v-signal)).sum(1,keepdims=True) / (weight * centered**2).sum(1,keepdims=True)
        pred = signal + amp * centered
        if np.any(pred <= 0):
            raise ValueError('竞争峰的原计数预测非正')
        weight = 1 / pred
    out[valid] = np.sum(pred-v+np.where(v>0,v*np.log(np.maximum(v,1)/pred),0),axis=1)
    return out


def full_height(cube, step, clock, workers=4):
    nr, nc, n = cube.shape
    period = n * step
    q, s = clock.frequency, clock.source
    bins = np.rint(q * period / (2*np.pi)).astype(int)
    if (not np.allclose(q * period, 2*np.pi*bins) or np.any(np.diff(bins) <= 0)
            or bins[0] < 1):
        raise ValueError('整周期计数搜索需要无逐帧光度项与正频率的整周期共同复谱')
    size = next_fast_len(8 * int(bins[-1]) + 1, real=True)
    table = build_template(q, s, period)
    output = np.empty((nr,nc))
    ambiguity = np.zeros((nr,nc),bool)
    # 小块中心只用来筛选峰。最大空间失配控制在最高光学频率的 0.04 rad 内；
    # 每个像素及其竞争峰的最终估计都使用各自精确的倾斜坐标。
    def span(count, tilt):
        return max(1,min(48,int(.02*(count-1)/max(q[-1]*max(abs(tilt)),1e-12))+1))
    sy, sx = span(nr,clock.tilt[1]), span(nc,clock.tilt[0])
    def block(pos):
        row,col = pos
        rr,cc = np.mgrid[row:min(nr,row+sy),col:min(nc,col+sx)]
        x = 2*cc.ravel()/(nc-1)-1
        y = 2*rr.ravel()/(nr-1)-1
        data = np.ascontiguousarray(cube[row:row+sy,col:col+sx].reshape(-1,n),dtype=np.float32)
        z = clock.axis + x.mean()*clock.tilt[0] + y.mean()*clock.tilt[1]
        e = np.exp(1j*z[:,None]*q)
        packed = np.zeros((n,size//2+1),complex)
        packed[:,bins] = (e*s).conj()
        packet = irfft(packed,n=size,axis=1)*(size/2)
        norm = np.sqrt(np.sum((packet-packet.mean(axis=0))**2,axis=0))
        if np.any(norm <= 0):
            raise ValueError('高度候选没有波形能量')
        # 不等距坐标只影响傅里叶矩。在每个高度处精确补偿模板能量和直流投影。
        ec = e-e.mean(axis=0)
        op = np.ascontiguousarray(np.column_stack((ec.real,ec.imag)),dtype=np.float32)
        centered = data-data.mean(1,keepdims=True)
        moments = centered @ op
        k = len(q)
        packed = np.zeros((len(data),size//2+1),dtype=np.complex64)
        packed[:,bins] = ((moments[:,:k]+1j*moments[:,k:])*s).conj()
        scores = irfft(packed,n=size,axis=1)
        scores *= np.asarray((size/2)/norm,dtype=np.float32)
        energy = np.sum(centered**2,axis=1)
        variance = np.maximum(data.mean(1),1.)
        best,ids,alt = _peaks(scores,energy,variance,n,period/size)
        data = data.astype(float)
        args = clock.axis,clock.tilt
        def refine(v, xx, yy, h):
            finite=np.isfinite(h)
            if finite.all():
                return refine_height(v,*args,xx,yy,h,table)
            answer=np.full(len(h),np.nan)
            if finite.any():
                answer[finite]=refine_height(v[finite],*args,xx[finite],yy[finite],h[finite],table)
            return answer
        h = refine(data,x,y,best)
        changed = 0
        if len(ids):
            affected = np.unique(ids)
            ambiguity[rr.ravel()[affected],cc.ravel()[affected]]=True
            losses = np.full(len(data),np.inf)
            losses[affected] = _loss(data[affected],x[affected],y[affected],h[affected],clock,table)
            for start in range(0,len(ids),256):
                idx = ids[start:start+256]
                heights = refine(data[idx],x[idx],y[idx],alt[start:start+256])
                cost = _loss(data[idx],x[idx],y[idx],heights,clock,table)
                for j in np.flatnonzero(cost < losses[idx]):
                    p = idx[j]
                    if cost[j] < losses[p]:
                        h[p],losses[p] = heights[j],cost[j]
                        changed += 1
        output[row:row+sy,col:col+sx] = h.reshape(rr.shape)
        return len(ids),changed
    tiles = ((r,c) for r in range(0,nr,sy) for c in range(0,nc,sx))
    with ThreadPoolExecutor(workers,initializer=set_num_threads,initargs=(1,)) as pool:
        counts = np.sum(list(pool.map(block,tiles)),axis=0)
    info=dict(extra_peaks=int(counts[0]),winning_updates=int(counts[1]),grid=size,tile=[sy,sx])
    output,info['group_orders']=resolve(cube,clock,step,output,ambiguity)
    return output,info
