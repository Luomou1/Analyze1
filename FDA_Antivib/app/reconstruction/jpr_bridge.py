"""LG-JPR原Metro适配函数：函数体逐字保留，仅在本项目声明其接口类型。"""
from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from typing import Final
import json
import numpy as np
from numpy.typing import NDArray
from app.reconstruction.metro.errors import ErrorCode,MetroError

FloatArray=NDArray[np.float64]
DiagnosticValue=np.ndarray|float|int|str|bool
Progress=Callable[[int,str],None]
MAX_REFERENCE_OBSERVATIONS: Final=4_000_000

@dataclass(frozen=True,slots=True)
class AnalysisConfig:
    step_um: float
    start_um: float=0.
    maximum: float=4095.
    jpr_reference_stride: int=0
    jpr_block_pixels: int=2048

@dataclass(frozen=True,slots=True)
class JprResult:
    height_um: FloatArray
    diagnostics: dict[str,DiagnosticValue]

def reconstruct_lg_jpr(cube: NDArray[np.floating],config: AnalysisConfig,
                       progress: Progress|None=None) -> JprResult:
    """与冻结API相同初值、40次预算和top8；只增加分块进度/取消与扫描原点。"""
    from jpr_v02.api import PRESET,verify_release
    signature=verify_release()
    from jpr_v02.initializer import learn
    from jpr_v02.model import fit
    from jpr_v02.budget_height import recover
    verify_release()
    if config.maximum!=4095.:
        raise MetroError(ErrorCode.INPUT,'LG-JPR v0.2需要满量程4095的12位有效计数，请在导入时选择正确的Mono12编码。')
    if cube.ndim!=3 or min(cube.shape[:2])<2 or cube.shape[-1]<16:
        raise MetroError(ErrorCode.INPUT,'LG-JPR v0.2至少需要二维空间点和16个实际扫描帧。')
    reference=config.jpr_reference_stride or max(1,int(np.ceil(np.sqrt(np.prod(cube.shape[:2])/5120))))
    reference_shape=tuple(len(range(0,n,reference)) for n in cube.shape[:2])
    if int(np.prod(reference_shape))*cube.shape[-1]>MAX_REFERENCE_OBSERVATIONS:
        raise MetroError(ErrorCode.CONFIG,'公共参考规模过大，初始化特征会占用过多内存；请选择自动参考间隔，或增大参考间隔。输出像素不会因此减少。')
    sample=np.ascontiguousarray(cube[::reference,::reference])
    if min(sample.shape[:2])<2 or np.prod(sample.shape[:2])<64:
        raise MetroError(ErrorCode.CONFIG,'参考空间间隔过大：LG-JPR公共拟合至少需要二维64个参考像素；请减小间隔或选自动。')
    flat=cube.reshape(-1,cube.shape[-1]);block=config.jpr_block_pixels
    for begin in range(0,len(flat),block):
        value=flat[begin:begin+block]
        if not np.isfinite(value).all() or np.any(value<0) or np.any(value>4095):
            raise MetroError(ErrorCode.INPUT,'LG-JPR v0.2只接受0～4095已解码计数；不能重复右移或按满量程偷偷缩放。')
    if progress:progress(5,'LG-JPR v0.2：学习公共响应初值')
    raw=sample.reshape(-1,sample.shape[-1]).astype(float)
    context,width,initial=learn(raw,config.step_um,sample.shape[:2],PRESET)
    if progress:progress(15,'LG-JPR v0.2：联合估计公共相位与响应')
    context,width,history=fit(raw,config.step_um,context,width,PRESET)
    height=np.full(len(flat),np.nan);valid=np.zeros(len(flat),bool);qualified=0;nonstationary=0
    # 沿空间分块，每块仍使用全部真实帧。取消由现有Worker进度回调抛出，绝不强杀线程。
    for begin in range(0,len(flat),block):
        end=min(begin+block,len(flat))
        if progress:progress(30+int(65*begin/len(flat)),f'LG-JPR v0.2：逐点高度 {begin}/{len(flat)}')
        h,v,diag=recover(flat[begin:end],config.step_um,context,width,8)
        height[begin:end]=h;valid[begin:end]=v
        qualified+=diag['qualified_pixels'];nonstationary+=diag['nonstationary_pixels']
    if verify_release()!=signature:raise MetroError(ErrorCode.CONFIG,'运行期间LG-JPR v0.2冻结实现变化，结果未交付。')
    if progress:progress(97,'LG-JPR v0.2：整理有效面形')
    height=np.where(valid,height+config.start_um,np.nan).reshape(cube.shape[:2])
    active=np.any(context['weight'][context['training_pixels']]>0,axis=0)
    diagnostics: dict[str,DiagnosticValue]={
        'jpr_version':'0.2','jpr_release_sha256':signature,'jpr_frame_count':cube.shape[-1],
        'jpr_reference_stride':reference,'jpr_block_pixels':block,'jpr_width_um':float(width),
        'jpr_carrier_rad_per_um':float(context['q']),'jpr_gauge_um':float(context['gauge']),
        'jpr_source_coefficients':np.asarray(context['source_coefficients'],dtype=float),
        'jpr_common_phase_rad':np.asarray(context['temporal_phase'],dtype=float),
        'jpr_phase_support':active.astype(float),'jpr_phase_rank':initial['phase_basis_actual_rank'],
        'jpr_qualified_pixels':qualified,'jpr_nonstationary_pixels':nonstationary,
        'jpr_raw_fit_iterations':len(history),'jpr_fit_history_json':json.dumps(history,ensure_ascii=False),
        'jpr_status':'研究候选；公共相位不唯一等同机械位移','jpr_spatial_height_smoothing':0,
        'jpr_coarse_role':'无独立粗高度输出','spectrum_role':'完整扫描原始计数剖面目标；非局部FFT重建'}
    return JprResult(height,diagnostics)
