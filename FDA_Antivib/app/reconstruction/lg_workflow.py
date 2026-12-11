"""LG主程序适配：保留原参考网格审核，完整像素独立恢复，不写测试缓存。"""
from functools import lru_cache
from typing import Final

import numpy as np

from app.reconstruction.gfda_1_config import Gfda1Config
from app.reconstruction.gfda_inverse import source_bins
from app.reconstruction.lg_core.algorithm import run_lg
from app.reconstruction.lg_core.errors import LgError
from app.reconstruction.lg_core.model import make_kernel, refine_heights
from app.reconstruction.lg_core.source_spectrum import MEASURED_SPECTRUM

REFERENCE_STRIDE: Final = 16
HEIGHT_BLOCK: Final = 4096


@lru_cache(maxsize=1)
def measured_kernel():
    """与原LG的measured_kernel使用相同波长/强度、NA和谱基数。"""
    spectrum = np.asarray(MEASURED_SPECTRUM,dtype=float)
    return make_kernel(spectrum[:,0],spectrum[:,1],na=.3,count=12)


def learn_correction(cube,step_um,start_um=0.,progress=None):
    """沿用原LG参考网格及五折/双空间审核；此网格不替代最终整图恢复。"""
    from app.reconstruction.engine import analyze
    reference = np.ascontiguousarray(cube[::REFERENCE_STRIDE,::REFERENCE_STRIDE,:])
    if min(reference.shape[:2]) < 32:
        raise LgError('LG参考网格不足：原算法的双空间审核需要至少512×512原始像素。')
    seed = analyze(reference,step_um,mode='gfda_1',start_um=start_um,
        gfda_1_config=Gfda1Config(),progress=progress)
    height,z = seed['h_prime'],seed['scan_positions_used_um']
    confidence = seed['scan_step_confidence']>0
    active = np.r_[confidence,False] | np.r_[False,confidence]
    raw = reference.reshape(-1,len(z))
    yy,xx = np.indices(height.shape)
    fold = ((xx//8+2*(yy//8))%4).ravel()
    good = np.isfinite(height.ravel()) & (raw.max(axis=1)<4095)
    train = np.flatnonzero(good & (fold<2))[::2]
    if len(train)<32:
        raise LgError('LG有效参考像素不足，不猜测公共运动。')
    bins = source_bins(raw[train],z,step_um,3)
    omega = 2*np.pi*bins/(len(z)*step_um)
    unused,positions,q,decisions = run_lg(reference,z,height,active,measured_kernel(),omega)
    return positions-z,q,decisions,reference.shape


def analyze_lg(cube,step_um,start_um=0.,maximum=4095.,progress=None,
               common_k0=None,calibration_path=None):
    """公共修正来自原LG审核；最终每个有效原始像素使用其全部真实帧。"""
    from app.reconstruction.engine import analyze
    if common_k0 is not None:
        raise LgError('LG使用GFDA-1自动建立尺度，不接受手动公共K0。')
    if calibration_path is not None:
        raise LgError('LG按本次数据估计修正，不接受外部GFDA校正文件。')
    if maximum != 4095:
        raise LgError('LG现有模型面向本系统Mono12强度，请使用Mono12图像输入。')
    if cube.ndim!=3 or cube.shape[-1]<10 or not np.isfinite(cube).all():
        raise LgError('LG需要有限H×W×N完整干涉图。')
    notify = (lambda n: progress(int(n*.15))) if progress else None
    delta,q,decisions,reference_shape = learn_correction(cube,step_um,start_um,notify)
    if progress:
        progress(40)
    result = analyze(cube,step_um,mode='gfda_1',start_um=start_um,
        gfda_1_config=Gfda1Config(),progress=(lambda n: progress(40+int(n*.35))) if progress else None)
    seed = result['h_prime']
    seed_positions = result['scan_positions_used_um'].copy()
    positions = seed_positions+delta
    height = seed.copy()
    if decisions['spectrum_accepted']:
        raw = cube.reshape(-1,cube.shape[-1])
        initial = seed.ravel()/1000
        valid = np.isfinite(initial) & (raw.max(axis=1)<4095)
        rows = np.flatnonzero(valid)
        height = np.full(seed.size,np.nan)
        # 原实现的128像素局部迭代保持不变；外部分块仅限制内存和释放预测阵列。
        for begin in range(0,len(rows),HEIGHT_BLOCK):
            selected = rows[begin:begin+HEIGHT_BLOCK]
            fit = refine_heights(raw[selected],positions,initial[selected],measured_kernel(),q)
            height[selected] = fit.heights*1000
            if progress:
                progress(75+int(24*(begin+len(selected))/len(rows)))
        height = height.reshape(seed.shape)
    result.update({'analysis_method':'lg','analysis_mode':'lg','h_prime':height,'heightMap_prime':height,
        'valid_mask':np.isfinite(height),'lg_applied':True,'lg_decisions':decisions,
        'lg_coefficients':q,'lg_reference_stride':REFERENCE_STRIDE,'lg_reference_shape':reference_shape,
        'lg_seed_height_nm':seed,'lg_seed_positions_um':seed_positions,
        'scan_positions_used_um':positions,'scan_positions_estimated_raw_um':positions,
        'scan_step_used_um':np.diff(positions),
        'scan_position_correction_um':positions-result['scan_positions_raw_um'],
        'phase_role':'GFDA-1初始化相位','height_role':'GFDA-1初始粗高度',
        'implementation_scope':'原LG共享连续互谱、干扰量正交运动和双空间/五折时间审核；原16倍参考网格学习修正，整幅原始像素独立高度恢复；无空间平均或结果择优'})
    if progress:
        progress(100)
    return result
