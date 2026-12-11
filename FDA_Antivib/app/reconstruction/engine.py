"""各重建工作流显式调度；普通FDA使用独立的Core前端和级次分析。"""
import numpy as np
from app.reconstruction.spectrum import reconstruct_spectrum
from app.reconstruction.high1g import reconstruct_high1g
from app.reconstruction.high import reconstruct_high
from app.reconstruction.high2g import reconstruct_high2g
from app.reconstruction.antivib_config import ANTIVIB_MODES
from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID


def analyze(cube,step_um,mode='normal',start_um=0,maximum=4095,progress=None,unwrap_method="exe",window_size=3,common_k0=None,gfda_calibration_path=None,fda_config=None,peak_frames=None,input_valid=None,full_scan=None,active_start_frame=0,high2g_new_config=None,high2g64_auto_band=True,metro_options=None,gfda_1_config=None):
    if mode in BRIDGE_MODES:
        from app.reconstruction.bridgev2 import analyze_bridgev2
        if gfda_calibration_path is not None:
            raise ValueError('BridgeV2 不读取 GFDA 校正文件。')
        return analyze_bridgev2(cube, step_um, start_um, maximum, common_k0, progress, mode=mode)
    if mode == 'sfv4':
        from app.reconstruction.sfv4_workflow import analyze_sfv4
        if common_k0 is not None or gfda_calibration_path is not None:
            raise ValueError('SF-V4 从本轮条纹估计载频和扫描轨迹，请使用自动设置。')
        return analyze_sfv4(cube, step_um, start_um, maximum, progress)
    if mode in ANTIVIB_MODES:
        from app.reconstruction.antivib_workflow import analyze_antivib
        return analyze_antivib(cube,step_um,mode,start_um,maximum,progress,
                               common_k0,gfda_calibration_path)
    if mode == 'lg_jpr_v02':
        from app.reconstruction.jpr_workflow import analyze_jpr
        return analyze_jpr(np.asarray(cube),step_um,start_um,maximum,progress,common_k0)
    if mode == 'lg':
        from app.reconstruction.lg_workflow import analyze_lg
        return analyze_lg(np.asarray(cube),step_um,start_um,maximum,progress,common_k0,gfda_calibration_path)
    if mode in {'gfda-metro', 'modelfit', 'originmodelfit'}:
        from app.reconstruction.metro_workflows import analyze_metro
        return analyze_metro(np.asarray(cube),step_um,mode,start_um,maximum,progress,
            common_k0,gfda_calibration_path,metro_options)
    if mode not in {'normal','high','high1g','high2g','high2g-new','high2g-64','gfda','gfda_1','fda'}:raise ValueError(f'未知重建模式：{mode}')
    if mode == 'gfda_1' and common_k0 is not None:
        raise ValueError('GFDA-1 使用所选前端自动建立载频尺度。')
    if common_k0 is not None and (not np.isfinite(common_k0) or common_k0<=0):
        raise ValueError("手动公共K0必须为有限正数。")
    gfda_diagnostics={}
    high2g64_diagnostics={}
    if mode == 'high2g-new':
        from app.reconstruction.high2g_new import reconstruct_high2g_new_spectrum
        front,high2g64_diagnostics=reconstruct_high2g_new_spectrum(cube,step_um,start_um,maximum,
            unwrap_method=unwrap_method,window_size=window_size,progress=progress,config=high2g_new_config)
    elif mode == 'high2g-64':
        from app.reconstruction.high2g_64 import reconstruct_high2g_64_spectrum
        front,high2g64_diagnostics=reconstruct_high2g_64_spectrum(cube,step_um,start_um,maximum,
            unwrap_method=unwrap_method,window_size=window_size,progress=progress,
            automatic_power_band=high2g64_auto_band)
    elif mode == 'fda':
        from app.reconstruction.fda_spectrum import reconstruct_fda_spectrum
        from app.reconstruction.fda_config import FdaConfig
        fda_config = FdaConfig() if fda_config is None else fda_config
        front=reconstruct_fda_spectrum(cube,step_um,start_um,maximum,progress,
            config=fda_config,peak_frames=peak_frames,input_valid=input_valid)
    elif mode == 'gfda_1':
        from app.reconstruction.gfda_1 import reconstruct_gfda_1
        front,gfda_diagnostics=reconstruct_gfda_1(cube,step_um,start_um,maximum,window_size,
            gfda_1_config,gfda_calibration_path,progress)
    elif mode == 'gfda':
        from app.reconstruction.gfda import reconstruct_gfda
        front,gfda_diagnostics=reconstruct_gfda(cube,step_um,start_um,maximum,window_size,
                                               common_k0,gfda_calibration_path,progress)
    else:
        front=reconstruct_spectrum(cube,step_um,start_um,maximum,progress=progress,unwrap_method=unwrap_method,window_size=window_size)
    if not front.valid.any():
        if mode in {'high2g-64','high2g-new'}:
            from app.reconstruction.high2g_64 import PeakStatus
            name='high2g-new' if mode == 'high2g-new' else 'High2G-64'
            prefix='high2g_new' if mode == 'high2g-new' else 'high2g64'
            status=high2g64_diagnostics[f'{prefix}_peak_status_map']
            reasons=((PeakStatus.WINDOW_INCOMPLETE,'窗口不足'),
                     (PeakStatus.NO_POSITIVE_DIFFERENCE,'无正向差分'),
                     (PeakStatus.SATURATED,'强度饱和'),
                     (PeakStatus.NO_POWER_PEAK,'无合格功率峰'),
                     (PeakStatus.INSUFFICIENT_POWER_BAND,'连续合格频点不足三个'),
                     (PeakStatus.FIT_FAILED,'相位拟合失败'))
            details='；'.join(f'{label}{int(np.count_nonzero(status & flag))}个'
                             for flag,label in reasons if np.any(status & flag))
            raise ValueError(f'{name} 没有有效像素：{details}。')
        raise ValueError('普通FDA没有通过窗口和频谱功率检查的有效像素。' if mode == 'fda' else '没有通过功率和饱和检查的有效像素。')
    match mode:
        case 'normal':height=front.coarse_um.copy();diagnostics={}
        case 'high':height,diagnostics=reconstruct_high(front)
        case 'high1g':height,diagnostics=reconstruct_high1g(front,common_k0=common_k0)
        case 'high2g' | 'high2g-new' | 'high2g-64' | 'gfda' | 'gfda_1':height,diagnostics=reconstruct_high2g(front,common_k0=common_k0)
        case 'fda':
            from app.reconstruction.fda_orders import reconstruct_fda
            height,diagnostics=reconstruct_fda(front,fda_config)
    k=float(front.peak_bin[front.valid].mean())*np.pi/(front.frame_count*front.step_um)
    automatic_k=k
    if mode in {'high1g','high2g','high2g-new','high2g-64','gfda'} and common_k0 is not None:k=float(common_k0)
    result={'automatic_k0_value':automatic_k,'k0_source':'manual' if mode in {'high1g','high2g','high2g-new','high2g-64','gfda'} and common_k0 is not None else 'automatic','h':front.coarse_um*1000,'h_prime':height*1000,
            'phi0':front.phase,'phi0_map':front.phase,
            'heightMap':front.coarse_um*1000,'heightMap_prime':height*1000,
            'k0_value':k,'k0_index':int(round(k*front.frame_count*front.step_um/np.pi)),
            'fft_length':front.frame_count,'analysis_method':mode,'analysis_mode':mode,
            'theta_map':front.coarse_um*2*k,'fit_slope_map':front.slope,
            'fit_intercept_map':front.intercept,'peak_bin_map':front.peak_bin,
            'valid_band_start':front.bin_start,'valid_band_end':front.bin_end,
            'valid_mask':front.valid,'reference_origin_um':front.reference_um,
            'fringe_order_map':np.rint((height-front.coarse_um)*k/np.pi),
            'implementation_scope':'EXE分支结构，实际N帧浮点强度适配；单材料无色散标定'}
    result.update(diagnostics)
    result.update(gfda_diagnostics)
    result.update(high2g64_diagnostics)
    if mode == 'high2g-new':
        from dataclasses import asdict
        from app.reconstruction.high2g_new_config import High2GNewConfig
        result['high2g_new_settings']=asdict(high2g_new_config or High2GNewConfig())
        result['implementation_scope']='Metro前端：完整扫描两帧正差分、连续窗口、可选量化与搜索频带、float32尺度门限、左向右展开及左边界起最多8点拟合；后端使用High2G'
    if mode == 'high2g-64':
        result['implementation_scope']='完整扫描固定两帧最大正差分、不量化、连续原始64帧；自动严格连续功率带或Normal手动左右点数；窗口不足/无正差分/饱和/频谱不合格无效；后端使用High2G'
    if mode == 'fda':
        from dataclasses import asdict
        result['implementation_scope']='Core FDA峰帧与方向/窗口输入、连续功率带及按配置执行FringeOrderAnalysis；使用有效范围长度和NumPy FFT，省略强度回调'
        result['fda_config']=asdict(fda_config)
        result['fda_peak_frame_map']=front.peak_frame
        result['fda_phase_origin_um']=front.phase_origin_um
        result['fda_peak_source']='external' if peak_frames is not None else 'two_frame_positive_difference'
        result['fda_fit_valid_mask']=front.valid
        result['valid_mask']=np.isfinite(height)
        phase=front.intercept+front.slope*float(front.peak_bin[front.valid].mean())
        result['phi0']=phase;result['phi0_map']=phase
    if mode == 'gfda':
        result['implementation_scope']='GFDA空间相位与包络步进估计、配置绑定校正、实际N帧联合频谱反演和High 2G；共同轴向运动及可判定短倒退、单材料无色散标定'
    if progress:progress(100)
    return result


def preview_spectrum(intensity_data,step_size,candidate_ratio=.1,**options):
    method = options.get('analysis_method')
    # 未注册的 Bridge 标识不能回落到通用频谱预览，以免显示错误的 K0。
    if isinstance(method, str) and method.startswith("v8_3_1_bridge") and method not in BRIDGE_MODES:
        raise ValueError(f"未知重建模式：{method}")
    if method in BRIDGE_MODES:
        if options.get("sample_positions_um") is not None:
            raise ValueError("BridgeV2 自动 K0 需要均匀名义扫描步长。")
        if method == CENTROID:
            from app.reconstruction.bridgev2 import preview_centroid
            return preview_centroid(intensity_data, step_size, options.get('maximum_scan_value', 4095),
                                    options.get('progress'))
        # 峰值版直接复用与原 MATLAB 函数相同的全帧 High 2G 预览。
        options.update(window_size=3, unwrap_method='exe')
    if options.get('analysis_method') == 'sfv4':
        raise ValueError('SF-V4 在正式重建中估计本轮共同复谱。')
    if options.get('analysis_method') in ANTIVIB_MODES:
        raise ValueError('Antivib 由实测光谱约束直接重建，无需计算公共K0；请开始分析。')
    if options.get('analysis_method') == 'lg_jpr_v02':
        from app.reconstruction.jpr_workflow import preview_jpr
        if options.get('sample_positions_um') is not None:
            message='LG-JPR v0.2使用输入的名义步长，不接受外部非均匀采样坐标。'
            raise ValueError(message)
        return preview_jpr(np.asarray(intensity_data),step_size,
            options.get('maximum_scan_value',4095.),options.get('progress'))
    if options.get('analysis_method') == 'lg':
        from app.reconstruction.gfda_1_diagnostics import preview_spectrum as preview_gfda_1
        from app.reconstruction.gfda_1_config import Gfda1Config
        from app.reconstruction.lg_core.errors import LgError
        if options.get('maximum_scan_value',4095.) != 4095.:
            raise LgError('LG现有模型面向本系统Mono12强度，请使用Mono12图像输入。')
        if options.get('gfda_calibration_path') is not None:
            raise LgError('LG按本次数据估计修正，不接受外部GFDA校正文件。')
        initial_options = {**options,'gfda_1_config':Gfda1Config(),'gfda_calibration_path':None}
        result = preview_gfda_1(np.asarray(intensity_data),step_size,**initial_options)
        result.update(analysis_method='lg',window_name='LG初始化（GFDA-1）')
        return result
    if options.get('analysis_method') == 'gfda_1':
        from app.reconstruction.gfda_1_diagnostics import preview_spectrum as preview_gfda_1
        return preview_gfda_1(np.asarray(intensity_data),step_size,**options)
    """公共K0使用全部有效像素；抽样频谱仅为背景显示，不决定K0。"""
    if options.get("sample_positions_um") is not None:
        raise ValueError("公共K0当前要求均匀扫描步长。")
    if options.get('analysis_method') in {'gfda-metro', 'modelfit', 'originmodelfit'}:
        from app.reconstruction.metro_workflows import preview_metro
        return preview_metro(np.asarray(intensity_data),step_size,
            options.get('maximum_scan_value',4095),options.get('metro_options'),options.get('progress'),
            options['analysis_method'])
    if options.get('analysis_method') == 'high2g-new':
        from app.reconstruction.high2g_new_diagnostics import preview_high2g_new
        return preview_high2g_new(np.asarray(intensity_data),step_size,
            maximum=options.get('maximum_scan_value',4095),
            unwrap_method=options.get('unwrap_method','exe'),window_size=options.get('window_size',3),
            progress=options.get('progress'),config=options.get('high2g_new_config'))
    if options.get('analysis_method') == 'high2g-64':
        from app.reconstruction.high2g_64_diagnostics import preview_high2g_64
        return preview_high2g_64(np.asarray(intensity_data),step_size,
            maximum=options.get('maximum_scan_value',4095),
            unwrap_method=options.get('unwrap_method','exe'),window_size=options.get('window_size',3),
            progress=options.get('progress'),automatic_power_band=options.get('high2g64_auto_band',True))
    if options.get('analysis_method') == 'gfda':
        from app.reconstruction.gfda import reconstruct_gfda
        from app.reconstruction.gfda_spectrum import nonuniform_spectrum
        data=np.asarray(intensity_data);n=data.shape[-1]
        front,details=reconstruct_gfda(data,step_size,options.get('start_um',0.),
            options.get('maximum_scan_value',4095),options.get('window_size',3),None,
            options.get('gfda_calibration_path'),options.get('progress'))
        common=float(front.peak_bin[front.valid].mean())*np.pi/(n*step_size)
        indices=np.flatnonzero(front.valid.ravel())
        sampled=data.reshape(-1,n)[indices[::max(1,int(np.ceil(len(indices)/2048)))]]
        signal=sampled-np.median(sampled,axis=1,keepdims=True)
        bins=np.arange(n//2+1,dtype=np.int64)
        reconstructed_bins=details['gfda_inverse_bins']
        spectrum=np.full(len(bins),np.nan)
        spectrum[reconstructed_bins]=np.median(np.abs(nonuniform_spectrum(signal,
            details['scan_positions_used_um'],reconstructed_bins,step_size))*2/n,axis=0)
        spectrum[0]=0.;k=bins*np.pi/(n*step_size)
        return {'k_axis':k,'spectrum':spectrum,'k0_value':common,
            'peak_index':int(round(common*n*step_size/np.pi)),
            'peak_value':float(np.interp(common,k,spectrum)),
            'peak_prominence':float(np.interp(common,k,spectrum)),
            'candidate_count':int(front.valid.sum()),'fft_length':n,
            'window_name':'GFDA实际坐标','zero_padding_mode':'none','gfda_applied':True,
            'gfda_scan_k0':details['gfda_scan_k0']}
    data=np.asarray(intensity_data);n=data.shape[-1]
    if options.get('analysis_method') == 'fda':
        from app.reconstruction.fda_spectrum import reconstruct_fda_spectrum
        from app.reconstruction.fda_config import FdaConfig
        front=reconstruct_fda_spectrum(data,step_size,options.get('start_um',0.),
            options.get("maximum_scan_value",4095),options.get("progress"),
            config=options.get('fda_config',FdaConfig()),peak_frames=options.get('peak_frames'),input_valid=options.get('input_valid'))
    else:
        front=reconstruct_spectrum(data,step_size,
            maximum=options.get("maximum_scan_value",4095),
            unwrap_method=options.get("unwrap_method","exe"),
            window_size=options.get("window_size",3),progress=options.get("progress"))
    if not front.valid.any():
        raise ValueError("没有有效像素，无法计算公共K0。")
    input_step=step_size
    n=front.frame_count;step_size=front.step_um
    common=float(front.peak_bin[front.valid].mean())*np.pi/(n*step_size)
    indices=np.flatnonzero(front.valid.ravel())
    stride=max(1,len(indices)//2048)
    selected=indices[::stride]
    sampled=data.reshape(-1,data.shape[-1])[selected].astype(float)
    if options.get('analysis_method') == 'fda':
        from app.reconstruction.fda_input import prepare_samples
        supplied=options.get('peak_frames')
        sampled=prepare_samples(sampled,input_step,options.get('fda_config',FdaConfig()),
            None if supplied is None else supplied.ravel()[selected]).signals
    spectrum=np.median(np.abs(np.fft.rfft(sampled-sampled.mean(1,keepdims=True),axis=1))*2/n,axis=0)
    k=np.arange(len(spectrum))*np.pi/(n*step_size)
    value=float(np.interp(common,k,spectrum))
    result = {'k_axis':k,'spectrum':spectrum,'k0_value':common,
            'peak_index':int(round(common*n*step_size/np.pi)),
            'peak_value':value,'peak_prominence':value,
            'candidate_count':int(front.valid.sum()),'fft_length':n,
            'window_name':'none','zero_padding_mode':'none'}
    if method in BRIDGE_MODES:
        result.update(analysis_method=method, window_name='矩形窗')
    return result
