"""以空间相位多样性测量波包尺度的慢位移，快速运动仍由 SF 原计数确定。"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert


def measure(cube,clock,scan,step):
    nr,nc,n=cube.shape
    rows,cols=np.mgrid[8:nr:9,5:nc:9]
    rows,cols=rows.ravel(),cols.ravel()
    v=cube[rows,cols].astype(float)
    x,y=2*cols/(nc-1)-1,2*rows/(nr-1)-1
    base=np.median(np.c_[v[:,:12],v[:,-12:]],axis=1,keepdims=True)
    noise=np.maximum(np.median(abs(np.c_[np.diff(v[:,:12]),np.diff(v[:,-12:])]),axis=1)/.9539,1.)
    u=v-base
    power=gaussian_filter1d(abs(hilbert(u,axis=1))**2,1.5,axis=1)
    peak=np.argmax(power,axis=1)
    peak_energy=np.max(power,axis=1)
    q=scan.observations['carrier_rad_um']
    # 参考相位直接取原生条纹在同一名义波数的复系数，独立于最终逐像素高度。
    phasor=u@np.exp(-1j*scan.nominal.axis*q)
    good=(v.max(1)<4095)&(peak_energy>100*noise**2)&(abs(phasor)>4*np.sqrt(n)*noise)
    phase=np.angle(phasor)
    amplitude=np.sqrt(np.maximum(peak_energy,1))
    samples=u/amplitude[:,None]
    blocks=(rows//64)*(1+(nc-1)//64)+cols//64
    edges=[]
    for j in scan.observations['observed_pair_indices']:
        mid=(clock.axis[j]+clock.axis[j+1])/2
        # 同一组参考点同时估两帧；各曝光的多项式描述群延迟方向的光学包络。
        coord=(clock.axis[peak]-mid)/scan.extent
        keep=good&(abs(coord)<1)&(np.minimum(power[:,j],power[:,j+1])>.18*peak_energy)
        if keep.sum()<48:
            continue
        uu=coord[keep]
        pol=np.column_stack((np.ones(len(uu)),uu,uu**2))
        angles=[];influence=[]
        for t in (j,j+1):
            phi=phase[keep]+q*(x[keep]*clock.tilt[0,t]+y[keep]*clock.tilt[1,t])
            M=np.c_[np.cos(phi)[:,None]*pol,-np.sin(phi)[:,None]*pol]
            target=samples[keep,t]
            coeff,_,rank,singular=np.linalg.lstsq(M,target,rcond=None)
            if rank<6 or singular[0]>1e4*singular[-1]:
                break
            cs,sn=coeff[0],coeff[3]
            mag=cs*cs+sn*sn
            if mag<1e-4:
                break
            angles.append(np.arctan2(sn,cs))
            g=np.array([-sn,0.,0.,cs,0.,0.])/mag
            influence.append((M@np.linalg.solve(M.T@M,g))*(target-M@coeff))
        if len(angles)!=2:
            continue
        delta=np.angle(np.exp(1j*(angles[1]-angles[0])))
        reference=clock.axis[j+1]-clock.axis[j]
        delta+=2*np.pi*np.rint((q*reference-delta)/(2*np.pi))
        groups=np.bincount(blocks[keep],weights=influence[1]-influence[0])
        se=max(np.linalg.norm(groups),1/np.sqrt(keep.sum())*np.median(noise[keep]/amplitude[keep]))/q
        if se<step/4 and abs(delta/q-reference)<np.pi/(2*q):
            edges.append((j,delta/q-reference,se))
    if len(edges)<8:
        missing=(clock.axis.copy(),dict(spatial_pairs=len(edges),independent_intervals=0,
                                        observable=False,velocity_model='unobserved'))
        return missing,missing
    j,d,se=np.asarray(edges).T
    j=j.astype(int)
    frames=np.arange(n)
    from .velocity_model import interval_clock
    width=max(3,int(np.rint(scan.extent/step)))
    left,right,travel,var=[],[],[],[]
    for piece in np.split(np.arange(len(j)),np.flatnonzero(np.diff(j)!=1)+1):
        if len(piece)<max(3,width//2):
            continue
        for block in np.array_split(piece,max(1,int(np.rint(len(piece)/width)))):
            a,b=j[block[0]],j[block[-1]]+1
            left.append(a);right.append(b)
            travel.append(clock.axis[b]-clock.axis[a]+d[block].sum())
            var.append(np.sum(se[block])**2)
    measures=np.asarray(left,int),np.asarray(right,int),np.asarray(travel),np.asarray(var)
    axis,log=interval_clock(clock.axis,measures,support=clock.support)
    conservative=axis,dict(log,spatial_pairs=len(edges))
    # 波包宽度决定可独立分辨的慢变化尺度；固定一个平移自由度，不锁定两端坐标。
    knot_count=max(2,1+int(np.ceil((j.max()-j.min()+1)*step/(2*scan.extent))))
    knots=np.linspace(j.min(),j.max()+1,knot_count)
    design=CubicSpline(knots,np.eye(knot_count),bc_type='natural')(np.clip(frames,knots[0],knots[-1]))
    A=np.diff(design,axis=0)[j,1:]
    # 热噪声以外存在空间组之间的散布，按帧对残差估计，避免少量强参考支配整轮。
    alpha=np.linalg.lstsq(A,d,rcond=None)[0]
    for _ in range(8):
        residual=d-A@alpha
        scatter=1.4826*np.median(abs(residual-np.median(residual)))
        sigma=np.sqrt(se**2+scatter**2)
        weight=(1+(residual/sigma)**2)**(-.25)/sigma
        alpha=np.linalg.lstsq(A*weight[:,None],d*weight,rcond=None)[0]
    correction=design[:,1:]@alpha
    correction-=np.median(correction[j])
    flexible=clock.axis+correction,dict(spatial_pairs=len(edges),knots=knot_count,
               pair_residual_rms_nm=1000*float(np.sqrt(np.mean((d-A@alpha)**2))),
               step_correction_range_nm=(1000*np.array([min(np.diff(correction)),max(np.diff(correction))])).tolist())
    return conservative,flexible
