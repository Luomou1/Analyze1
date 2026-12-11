"""LG像素诊断：初始化频谱与最终共享谱模型明确分开。"""
import numpy as np

from app.reconstruction.gfda_1_diagnostics import pixel_diagnostics as seed_pixel
from app.reconstruction.lg_core.model import evaluate
from app.reconstruction.lg_workflow import measured_kernel


def pixel_diagnostics(cube,x,y,result):
    """频谱读取原GFDA-1快照，模型曲线使用正式LG坐标、互谱和最终高度。"""
    snapshot = {**result,'scan_positions_used_um':result['lg_seed_positions_um']}
    payload = seed_pixel(cube,x,y,snapshot)
    positions = np.asarray(result['scan_positions_used_um'])
    raw = np.asarray(cube[y,x],dtype=float)
    payload.update({'analysis_method':'lg','signal_x':positions,'signal_raw_y':raw,
        'signal_dc_y':raw-np.median(raw),'window_y':np.ones(len(raw)),
        'signal_windowed_y':raw,'lg_scope':'频谱为GFDA-1初始化；高度来自LG共享谱模型',
        'lg_prediction':None})
    height = float(result['h_prime'][y,x])
    if result['lg_decisions']['spectrum_accepted'] and np.isfinite(height):
        fit,unused = evaluate(raw[None],positions,np.array([height/1000]),
            measured_kernel(),np.asarray(result['lg_coefficients']))
        payload['lg_prediction'] = fit.prediction[0]
        payload['lg_scope'] += f'；模型残差RMS={fit.rmse[0]:.3f} counts'
    else:
        payload['lg_scope'] = '共享谱审核未接受，保留GFDA-1初始化高度；显示初始化频谱'
    return payload
