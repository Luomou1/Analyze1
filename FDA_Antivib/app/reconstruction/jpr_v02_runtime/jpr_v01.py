"""LG-JPR v0.1：冻结研究算法的独立内存API，不接入现有应用。"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
from pathlib import Path
import sys
from typing import Final
import numpy as np
from numpy.typing import NDArray

NAME: Final='LG-JPR'
VERSION: Final='0.1'
ROOT: Final=Path(__file__).resolve().parent
MANIFEST: Final=ROOT/'jpr_v01_manifest.json'
sys.path[:0]=[str(ROOT/'continuation/acquisition_pair'),str(ROOT/'continuation'),str(ROOT)]
from lg_io import Json


@dataclass(frozen=True,slots=True)
class Reconstruction:
    """高度与有效掩膜仅在RAM；高度单位µm，未去倾斜，未空间平滑。"""
    height_um: NDArray[np.float64]
    valid: NDArray[np.bool_]
    diagnostics: Json
    name: str=NAME
    version: str=VERSION


def verify_release(manifest: Path=MANIFEST) -> str:
    """依赖SHA不符则拒绝以v0.1名义计算，避免探索改变已交付行为。"""
    data=json.loads(manifest.read_text(encoding='utf8'))
    if data.get('name')!=NAME or data.get('version')!=VERSION or not data.get('files'):
        raise ValueError('LG-JPR v0.1冻结清单身份或文件列表错误')
    for relative,expected in data['files'].items():
        path=(manifest.parent/relative).resolve()
        if not path.is_relative_to(manifest.parent.resolve()) or not path.is_file():
            raise ValueError(f'冻结依赖路径无效：{relative}')
        with path.open('rb') as stream:
            actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=expected:
            raise ValueError(f'冻结实现已变化，不能冒充LG-JPR v0.1：{relative}')
        loaded=sys.modules.get(path.stem) if path.suffix=='.py' else None
        if loaded is not None and Path(getattr(loaded,'__file__','')).resolve()!=path:
            raise ValueError(f'同名模块来自其他目录，拒绝冒充冻结版本：{path.stem}')
    with manifest.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def reconstruct(cube: NDArray[np.floating],step_um: float,*,reference_stride: int|None=None,
                block_pixels: int=2048) -> Reconstruction:
    """原始已解码counts(Y,X,M)→相对高度；固定40预算，全部真实帧参与。"""
    if not np.isfinite(step_um) or step_um<=0:
        raise ValueError('名义步长必须为有限正数，单位µm')
    if cube.ndim!=3 or cube.shape[0]<2 or cube.shape[1]<2 or cube.shape[2]<16:
        raise ValueError('需要至少2×2空间点、16个实际连续帧的(Y,X,M)计数')
    if reference_stride is None:
        # 完整1280×1024默认取16；避免默认把全幅相位初始化展开成十余GB张量。
        reference_stride=max(1,int(np.ceil(np.sqrt(np.prod(cube.shape[:2])/5120))))
    if (not isinstance(reference_stride,Integral) or not isinstance(block_pixels,Integral)
            or isinstance(reference_stride,bool) or isinstance(block_pixels,bool)
            or reference_stride<1 or block_pixels<1):
        raise ValueError('参考空间间隔和块大小必须为正整数')
    reference_shape=cube[::reference_stride,::reference_stride].shape[:2]
    if min(reference_shape)<2 or np.prod(reference_shape)<64:
        raise ValueError('公共拟合参考需至少64空间点且两个空间维度各不少于2')
    if not np.isfinite(cube).all() or np.any(cube<0) or np.any(cube>4095):
        raise ValueError('只接受有限0..4095已解码计数；左对齐uint16须先右移4位')
    signature=verify_release()
    # 先检查冻结实现，再导入数值核心。参考只学习公共响应，不提供已知表面。
    from raw_global_recovery import learn_context,apply_context
    from raw_joint_phase_refine import refine_context
    sample=np.ascontiguousarray(cube[::reference_stride,::reference_stride])
    shape=sample.shape[:2];m=cube.shape[-1]
    context,width,diagnostic=learn_context(sample.reshape(-1,m).astype(float),step_um,shape)
    context,width,history=refine_context(sample.reshape(-1,m).astype(float),step_um,context,width,40)
    flat=cube.reshape(-1,m);height=np.full(len(flat),np.nan);valid=np.zeros(len(flat),bool)
    signal_qualified=0;nonstationary=0
    for begin in range(0,len(flat),block_pixels):
        end=min(len(flat),begin+block_pixels)
        height[begin:end],valid[begin:end],block=apply_context(flat[begin:end].astype(float),step_um,context,width)
        signal_qualified+=block['signal_qualification_passed_pixels']
        nonstationary+=block['raw_nonstationary_pixels']
    # 结束再查一次摘要，运行期间改变实现也不能标为同一冻结版本。
    if verify_release()!=signature:raise ValueError('冻结清单在计算期间改变')
    height=height.reshape(cube.shape[:2]);valid=valid.reshape(cube.shape[:2])
    height.setflags(write=False);valid.setflags(write=False)
    final={'algorithm_name':NAME,'algorithm_version':VERSION,'release_manifest_sha256':signature,
        'initialization_diagnostics':diagnostic,
        'raw_joint_history':history,'joint_iteration_budget':40,'final_width_um':width,
        'full_original_frame_count':m,'reference_spatial_stride':reference_stride,'block_pixels':block_pixels,
        'local_window_used':False,'high2g_used':False,'persistent_arrays':False,
        'height_unit':'um','spatial_height_smoothing':False,'known_plane_used':False,
        'common_phase_not_identified_as_mechanical_Z':True,'global_convergence_certified':False,
        'final_reconstruction':'full-scan raw counts OLS after joint phase/response/width update',
        'gaussian_envelope_approximation':True,'raw_counts_OLS_used':True,
        'noise_likelihood_calibrated':False,'signal_qualification_FPR_certified':False,
        'signal_qualification_passed_pixels':signal_qualified,'raw_nonstationary_pixels':nonstationary,
        'formal_lg_passed':False,'innovation_proven':False}
    return Reconstruction(height,valid,final)
