"""LG-JPR v0.2研究候选：一次公共拟合，再分块恢复独立像素高度。"""
from __future__ import annotations
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from time import perf_counter
import hashlib
import json
import sys
import numpy as np

LG=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LG),str(LG/'continuation'),str(LG/'continuation/acquisition_pair')]
import jpr_v01
from jpr_v02.config import Config

NAME='LG-JPR';VERSION='0.2';STATUS='research_candidate'
PRESET=Config('r3_full_joint_budget8',response_degree=3)
MANIFEST=Path(__file__).with_name('manifest.json')


@dataclass(frozen=True,slots=True)
class Reconstruction:
    """高度单位µm、未去倾斜；数组仅在内存，且禁止原地写入。"""
    height_um: np.ndarray
    valid: np.ndarray
    diagnostics: dict
    name: str=NAME
    version: str=VERSION


def verify_release() -> str:
    """v0.2与借用的v0.1数值依赖均核对，不改变冻结v0.1。"""
    parent=jpr_v01.verify_release()
    data=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if (data.get('name')!=NAME or data.get('version')!=VERSION or not data.get('files')
            or data.get('v01_manifest_sha256')!=parent):
        raise ValueError('v0.2清单身份或冻结依赖错误')
    for relative,expected in data['files'].items():
        path=(LG/relative).resolve()
        if not path.is_relative_to(LG) or not path.is_file():raise ValueError('v0.2清单路径无效')
        with path.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected:raise ValueError(f'v0.2研究候选源码变化：{relative}')
        if path.suffix=='.py':
            parts=Path(relative).with_suffix('').parts
            module='.'.join(parts[:-1] if parts[-1]=='__init__' else parts)
            loaded=sys.modules.get(module)
            if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=path:
                raise ValueError(f'v0.2已加载模块来自其他目录：{module}')
            main=sys.modules.get('__main__');main_file=getattr(main,'__file__',None)
            if (len(parts)==1 and main_file and Path(main_file).name==path.name
                    and Path(main_file).resolve()!=path):
                raise ValueError('v0.2独立入口来自其他目录')
    return hashlib.sha256(MANIFEST.read_bytes()).hexdigest()


def reconstruct(cube: np.ndarray,step_um: float,*,reference_stride: int|None=None) -> Reconstruction:
    """固定R3/完整受支持共同相位/单一联合宽度/top8；全部实际帧进入原始计数目标。"""
    if not np.isfinite(step_um) or step_um<=0:raise ValueError('名义步长须为有限正数µm')
    if cube.ndim!=3 or min(cube.shape[:2])<2 or cube.shape[2]<16:
        raise ValueError('需要至少2×2空间点和16个实际连续帧')
    if reference_stride is None:
        reference_stride=max(1,int(np.ceil(np.sqrt(np.prod(cube.shape[:2])/5120))))
    if (not isinstance(reference_stride,Integral) or isinstance(reference_stride,bool) or reference_stride<1):
        raise ValueError('参考空间间隔须为正整数')
    sample=np.ascontiguousarray(cube[::reference_stride,::reference_stride])
    if min(sample.shape[:2])<2 or np.prod(sample.shape[:2])<64:
        raise ValueError('公共拟合至少需要二维64个参考像素')
    # 分块验证避免在全幅上同时生成多个巨型布尔临时张量。
    flat=cube.reshape(-1,cube.shape[-1])
    for begin in range(0,len(flat),2048):
        block=flat[begin:begin+2048]
        if not np.isfinite(block).all() or np.any(block<0) or np.any(block>4095):
            raise ValueError('需要有限0..4095已解码counts，Mono12左对齐须先右移4位')
    signature=verify_release()
    # 验证磁盘与已加载完整包名后再获取数值函数，拒绝复用异目录模块缓存。
    from jpr_v02.initializer import learn
    from jpr_v02.model import fit
    from jpr_v02.budget_height import recover
    verify_release();start=perf_counter();raw=sample.reshape(-1,sample.shape[-1]).astype(float)
    context,width,initial=learn(raw,step_um,sample.shape[:2],PRESET);initial_seconds=perf_counter()-start
    begun=perf_counter();context,width,history=fit(raw,step_um,context,width,PRESET);fit_seconds=perf_counter()-begun
    begun=perf_counter();height,valid,search=recover(flat,step_um,context,width,8);height_seconds=perf_counter()-begun
    if verify_release()!=signature:raise ValueError('运行期间v0.2研究清单变化')
    height=height.reshape(cube.shape[:2]);valid=valid.reshape(cube.shape[:2])
    height.setflags(write=False);valid.setflags(write=False)
    return Reconstruction(height,valid,{
        'algorithm':f'{NAME} v{VERSION}','status':STATUS,'release_manifest_sha256':signature,
        'preset':PRESET.label,'response_degree':3,'phase_rank_requested':'complete_supported_zero_affine',
        'phase_rank_actual':initial['phase_basis_actual_rank'],'joint_width_um':width,
        'initializer':initial,'fit_history':history,'search':search,
        'initialization_seconds':initial_seconds,'fit_seconds':fit_seconds,'height_seconds':height_seconds,
        'compute_seconds_including_first_use_JIT':perf_counter()-start,
        'all_original_frames':cube.shape[-1],'reference_spatial_stride':reference_stride,
        'persistent_arrays':False,'known_plane_used':False,'spatial_height_smoothing':False,
        'common_phase_identified_as_mechanical_Z':False,'local_window_used':False,
        'formal_lg_passed':False,'innovation_proven':False,
        'candidate_budget_no_missed_optimum_guarantee':False})
