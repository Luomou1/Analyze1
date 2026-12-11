"""整频带 SF 原计数目标。周期网格和它的伴随用于计算波形及源谱梯度。"""
import numpy as np
from numba import njit


@njit(nogil=True)
def _counts(axis,height,observed,sigma,table,slope,period):
    pixels,frames=observed.shape
    size=len(table);spacing=period/size
    dz=np.zeros(frames);dh=np.zeros(pixels)
    value_grad=np.zeros(size);slope_grad=np.zeros(size)
    wave=np.empty(frames);derivative=np.empty(frames);indices=np.empty(frames,np.int64);fraction=np.empty(frames)
    total_loss=0.;norm=frames;normalization=1./(pixels*frames)
    for p in range(pixels):
        mean_signal=mean_wave=0.
        for j in range(frames):
            pos=((axis[j]-height[p])%period)/spacing
            index=int(pos)%size;next_index=(index+1)%size;u=pos-int(pos);u2=u*u;u3=u2*u
            indices[j]=index;fraction[j]=u
            wave[j]=((2*u3-3*u2+1)*table[index]+(u3-2*u2+u)*spacing*slope[index]
                     +(-2*u3+3*u2)*table[next_index]+(u3-u2)*spacing*slope[next_index])
            derivative[j]=((6*u2-6*u)*(table[index]-table[next_index])/spacing
                           +(3*u2-4*u+1)*slope[index]+(3*u2-2*u)*slope[next_index])
            mean_wave+=wave[j];mean_signal+=observed[p,j]
        mean_wave/=norm;mean_signal/=norm
        cov=0.;variance=0.
        for j in range(frames):
            design=wave[j]-mean_wave
            cov+=design*observed[p,j];variance+=design*design
        amplitude=cov/variance;baseline=mean_signal-amplitude*mean_wave
        weight=normalization/(sigma[p]*sigma[p])
        for j in range(frames):
            light=baseline+amplitude*wave[j]
            error=light-observed[p,j]
            total_loss+=weight*error*error;grad=2*weight*error
            field_grad=grad*amplitude
            dz[j]+=field_grad*derivative[j];dh[p]-=field_grad*derivative[j]
            k=indices[j];l=(k+1)%size;u=fraction[j];u2=u*u;u3=u2*u
            value_grad[k]+=field_grad*(2*u3-3*u2+1);value_grad[l]+=field_grad*(-2*u3+3*u2)
            slope_grad[k]+=field_grad*(u3-2*u2+u)*spacing;slope_grad[l]+=field_grad*(u3-u2)*spacing
    return total_loss,dz,dh,value_grad,slope_grad


def make_objective(observed,sigma,q,period):
    """仅供完整连续波数网格；背景和调制度按与原始 SF 相同的最小二乘目标消去。"""
    observed=np.ascontiguousarray(observed);sigma=np.ascontiguousarray(sigma)
    bins=np.rint(q*period/(2*np.pi)).astype(int)
    size=1 << int(np.ceil(np.log2(max(2*bins[-1]+2,period/.0005))))
    if bins[0]<=0 or not np.allclose(q,2*np.pi*bins/period,rtol=1e-12,atol=1e-12):
        raise ValueError('快速目标需要原 SF 的周期频率网格')
    packed=np.zeros(size//2+1,complex)
    def evaluate(axis,height,source):
        packed[bins]=source
        wave=np.fft.irfft(packed,n=size)*(size/2)
        packed[bins]=1j*q*source
        slope=np.fft.irfft(packed,n=size)*(size/2)
        loss,dz,dh,gv,gs=_counts(axis,height,observed,sigma,wave,slope,period)
        ds=np.fft.rfft(gv)[bins]-1j*q*np.fft.rfft(gs)[bins]
        return loss,(dz,dh,ds)
    return evaluate
