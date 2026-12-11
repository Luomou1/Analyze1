"""V4 主流程。两次波形与倾斜拟合均使用同一轮的原始参考条纹。"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from types import SimpleNamespace
import numpy as np
from numba import set_num_threads

from .model import Clock, ReferenceProfiles
from .temporal import initial, packet_overlap, position_constraints, temporal_reference
from .coherent_fit import fit
from .motion import correct
from .spatial_phase import measure
from .validation import prediction_score


def _native_reference(cube):
    height,width,n=cube.shape
    # 原 SF 只保留隔行的 31 行参考带及每第 32 列。直接计算这 640 条模板观测，
    # 保存它们在整个探测器上的坐标，避免生成随后会丢弃的其余列。
    starts=np.arange(0,height-31,64)
    columns=np.arange(0,width,32)
    profiles=np.empty((len(starts),n,len(columns)))
    for i,start in enumerate(starts):
        profiles[i]=cube[start+1:start+32,::32,:].mean(axis=0,dtype=float).T
    centers=starts+16
    ref=ReferenceProfiles(profiles,centers/(height-1)*2-1)
    return ref,columns/(width-1)*2-1


def _reference_scan(cube,step):
    nominal=initial(cube,step)
    ref,x=_native_reference(cube)
    axis,obs,delay,response,extent=temporal_reference(cube,step,nominal)
    overlap=packet_overlap(cube)
    basis=position_constraints(overlap,axis,delay,response,extent)
    return SimpleNamespace(ref=ref,x=x,overlap=overlap,
                           nominal=nominal,axis=axis,observations=obs,delay=delay,response=response,
                           extent=extent,basis=basis)


def _wave_and_tilt(scan, step):
    spectrum=fit(scan.ref.profiles,step,scan.axis,scan.basis)
    motion=correct(scan.ref.profiles,spectrum,step,scan.ref.y,scan.basis,scan.x)
    n=len(motion.axis)
    clock=Clock(axis=motion.axis,support=spectrum.support,frequency=spectrum.frequency,
                source=spectrum.source,tilt=motion.tilt,gain=np.ones(n),offset=np.zeros(n),
                coefficients=np.empty(0),height=np.empty(0),selected=np.arange(len(spectrum.frequency)),
                contrast=np.ones(n),diagnostics_json='{}')
    return clock,dict(spectrum_iterations=spectrum.iterations,
                      tilt_iterations=motion.iterations)


def fit_clock(cube, step, *, workers=4):
    scan=_reference_scan(cube,step)
    clock,log=_wave_and_tilt(scan,step)
    def refit(axis):
        if np.array_equal(axis,clock.axis):
            return clock,log
        local=copy(scan)
        local.axis=axis
        local.basis=position_constraints(scan.overlap,axis,scan.delay,scan.response,scan.extent)
        return _wave_and_tilt(local,step)
    small,flex=measure(cube,clock,scan,step)
    decision=dict(criterion='heldout_raw_count_deviance',paired_pixels=0)
    winner=0
    if not np.array_equal(small[0],flex[0]):
        def fit_and_score(axis):
            solution=refit(axis)
            scores=prediction_score(cube,solution[0],step,return_pixels=True)[1]
            return solution,scores
        # 两种轨迹从同一只读参考起算，各自保有优化器状态。按固定顺序比较同一批留出点。
        with ThreadPoolExecutor(max_workers=min(2,workers),initializer=set_num_threads,initargs=(1,)) as pool:
            solutions,scores=zip(*pool.map(fit_and_score,(small[0],flex[0])))
        shared=np.isfinite(scores[0])&np.isfinite(scores[1])
        if shared.any():
            means=[float(np.mean(s[shared])) for s in scores]
            winner=int(means[1]<means[0])
            decision.update(paired_pixels=int(shared.sum()),deviance=means)
    else:
        solutions=[refit(small[0])]
    measured=(small[1],flex[1])[winner]
    clock,log=solutions[winner]
    return clock,dict(log,axis_model='count_selected',pair_observations=measured,
                      selection=dict(decision,model=('velocity','spectral_spatial')[winner]))
