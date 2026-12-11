"""LG-JPR v0.2独立主程序入口，保留原冻结预设、原强度与完整扫描。"""
import numpy as np

from app.reconstruction.jpr_bridge import AnalysisConfig,MAX_REFERENCE_OBSERVATIONS,reconstruct_lg_jpr
from app.reconstruction.jpr_runtime import runtime_context


class JprInputError(ValueError):
    """主程序接入层的输入错误，不改变冻结核的数值行为。"""

    message: str

    def __init__(self,message: str) -> None:
        self.message=message
        super().__init__(message)


def analyze_jpr(cube,step_um,start_um=0.,maximum=4095.,progress=None,common_k0=None):
    """只转换µm至nm；没有粗高度/像素相位时保留NaN，不用其他算法补造。"""
    if common_k0 is not None:
        raise JprInputError('LG-JPR v0.2自动学习载频，不接受手动公共K0。')
    if not np.isfinite(step_um) or step_um<=0:
        message='LG-JPR名义步长须为有限正数μm。'
        raise JprInputError(message)
    settings=AnalysisConfig(step_um=step_um,start_um=start_um,maximum=maximum)
    callback=(lambda n,message:progress(n)) if progress else None
    with runtime_context():
        recovered=reconstruct_lg_jpr(np.asarray(cube),settings,callback)
    height=recovered.height_um*1000
    missing=np.full(height.shape,np.nan)
    details=recovered.diagnostics
    return {'h':missing,'h_prime':height,'heightMap':missing,'heightMap_prime':height,
        'phi0':missing.copy(),'valid_mask':np.isfinite(height),
        'k0_value':details['jpr_carrier_rad_per_um']/2,'automatic_k0_value':details['jpr_carrier_rad_per_um']/2,
        'k0_source':'automatic','k0_index':-1,'fft_length':cube.shape[-1],
        'analysis_method':'lg_jpr_v02','analysis_mode':'lg_jpr_v02',
        'height_role':'无独立粗高度输出','phase_role':'无独立像素相位输出',
        'implementation_scope':'LG-JPR v0.2冻结R3/full-phase/joint-width/top8；完整扫描逐点高度恢复；公共相位不作为机械位移',
        **details,'jpr_start_um':float(start_um),'jpr_nominal_step_um':float(step_um)}


def preview_jpr(cube,step_um,maximum=4095.,progress=None):
    """预览使用同一冻结初始化的载频，不假装是High2G频谱或已完成补偿。"""
    if maximum!=4095.:
        raise JprInputError('LG-JPR v0.2需要Mono12已解码计数。')
    if not np.isfinite(step_um) or step_um<=0:
        message='LG-JPR名义步长须为有限正数μm。'
        raise JprInputError(message)
    data=np.asarray(cube)
    if data.ndim!=3 or min(data.shape[:2])<2 or data.shape[-1]<16:
        raise JprInputError('LG-JPR v0.2需要二维空间点和至少16帧。')
    stride=max(1,int(np.ceil(np.sqrt(np.prod(data.shape[:2])/5120))))
    sample=np.ascontiguousarray(data[::stride,::stride])
    if sample.size>MAX_REFERENCE_OBSERVATIONS:
        message='LG-JPR公共参考规模过大，初始化特征会占用过多内存。'
        raise JprInputError(message)
    if np.prod(sample.shape[:2])<64:
        raise JprInputError('LG-JPR公共拟合至少需要64个参考像素。')
    flat=data.reshape(-1,data.shape[-1])
    for begin in range(0,len(flat),2048):
        block=flat[begin:begin+2048]
        if not np.isfinite(block).all() or np.any(block<0) or np.any(block>4095):
            raise JprInputError('LG-JPR需要0..4095已解码计数，禁止重复缩放。')
    with runtime_context():
        from jpr_v02.api import PRESET,verify_release
        verify_release()
        from jpr_v02.initializer import learn
        context,unused,diagnostic=learn(sample.reshape(-1,data.shape[-1]).astype(float),step_um,sample.shape[:2],PRESET)
    raw=sample.reshape(-1,data.shape[-1]).astype(float)
    spectrum=np.median(abs(np.fft.rfft(raw-raw.mean(axis=1,keepdims=True),axis=1))*2/raw.shape[1],axis=0)
    k=np.arange(len(spectrum))*np.pi/(raw.shape[1]*step_um)
    carrier=float(context['q'])/2
    if progress:
        progress(100)
    return {'k_axis':k,'spectrum':spectrum,'k0_value':carrier,
        'peak_index':int(round(carrier*raw.shape[1]*step_um/np.pi)),
        'peak_value':float(np.interp(carrier,k,spectrum)),'peak_prominence':float(np.interp(carrier,k,spectrum)),
        'candidate_count':diagnostic['reference_pixels'],'fft_length':raw.shape[1],
        'window_name':'LG-JPR完整扫描初始化','zero_padding_mode':'none','analysis_method':'lg_jpr_v02'}
