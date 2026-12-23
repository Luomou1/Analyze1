from __future__ import annotations
"""GUI 后台 worker 模块。

包含两个 QObject worker：
- AnalysisWorker：执行完整分析与导出
- GlobalK0Worker：执行全局 K0 自动估计

两者都在独立线程运行，通过信号把进度和结果回传给主线程 UI。
"""

from pathlib import Path
from dataclasses import replace
from typing import assert_never

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from app.reconstruction.engine import analyze, preview_spectrum as estimate_global_k0
from app.reconstruction.antivib_config import ANTIVIB_MODES
from app.reconstruction.bridge_config import BRIDGE_MODES, CENTROID
from app.reconstruction.high2g_new_config import High2GNewConfig
from app.reconstruction.gfda_1_config import Gfda1Config, Gfda1SpectrumMode
from app.reconstruction.metro_options import MetroOptions
from app.reconstruction.metro_presentation import describe_metro_window
from app.core.result_model import AnalysisResult
from app.update_checker import UpdateInfo, check_latest_update, download_update
from app.pipeline.active_range import apply_active_range, apply_known_active_range
from app.pipeline.io import collect_image_files, load_intensity_cube, load_mat_intensity_cube
from app.pipeline.scan_log import load_actual_positions_um
from app.pipeline.session import AnalysisParams, AnalysisSession
from app.plotting.paper import save_paper_figures


def _frame_summary(mask) -> str:
    """按最终位置的观测标记列出原始帧号，不能把两个条纹段之间的空白算入。"""
    valid = np.asarray(mask, dtype=bool)
    runs = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    intervals = [str(a+1) if a+1 == b else f"{a+1}–{b}" for a, b in runs]
    summary = f"有效帧 {valid.sum()}/{valid.size}"
    return summary + ("，原始帧号 " + "、".join(intervals) if intervals else "")


def _describe_gfda_1(config: Gfda1Config, step_um: float, frames: int) -> str:
    """将正式分析与公共载频的日志绑定到同一个参数快照。"""
    length = config.window_length(step_um, frames)
    match config.spectrum_mode:
        case Gfda1SpectrumMode.LOCAL:
            scope = '逐像素连续局部窗口'
        case Gfda1SpectrumMode.FULL:
            scope = '完整扫描'
        case unreachable:
            assert_never(unreachable)
    return (f'GFDA-1 初始前端={config.frontend.value}；最终拟合={config.fit_mode.value}；保留全部 {frames} 帧；'
            f'非均匀频谱={scope}，N={length}，仅拟合载频附近有效频带。')


class AnalysisWorker(QObject):
    """分析任务 worker：负责加载数据、运行主算法、回传结果。"""

    progress = Signal(int)
    log = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, params: AnalysisParams) -> None:
        super().__init__()
        self.params = params
        self.last_cube: np.ndarray | None = None
        self.last_full_cube: np.ndarray | None = None
        # 记录“分析阶段”最近一次已经发出的 GUI 进度。
        # 这样可以避免底层回调重复上报同一个百分比，导致进度条抖动或倒退。
        self._last_analysis_progress = 35


    def _resolve_sample_positions(self, sample_count: int) -> np.ndarray | None:
        """按采样模式解析并校验 sample positions。"""
        if self.params.analysis_method in {"sfv4", CENTROID}:
            return None
        if self.params.sampling_mode != "nonuniform":
            return None
        if self.params.scan_log_path is None:
            raise ValueError("Non-uniform sampling requires a scan_log.txt path.")
        positions = load_actual_positions_um(self.params.scan_log_path)
        if positions.shape[0] != sample_count:
            raise ValueError(
                f"Sample position count ({positions.shape[0]}) does not match image count ({sample_count})."
            )
        self.params.sample_positions_um = positions
        return positions

    def _load_input_cube(self) -> np.ndarray:
        """按数据来源加载输入立方体，并输出对应日志。"""
        if self.params.data_source == "mat_file":
            if self.params.mat_path is None:
                raise ValueError("MAT data source requires a MAT file path.")
            self.progress.emit(10)
            self.log.emit(f"正在加载 MAT 数据: {self.params.mat_path.name}")
            cube = load_mat_intensity_cube(self.params.mat_path)
            self.log.emit(f"MAT 数据已加载，尺寸={cube.shape}")
            return cube

        if self.params.analysis_method == 'sfv4':
            from spectra_f_v4.raw import read_cube
            self.progress.emit(10)
            self.log.emit('正在读取单轮 Mono12 原始帧')
            return read_cube(self.params.folder)
        self.log.emit("\u6b63\u5728\u6536\u96c6\u56fe\u50cf\u6587\u4ef6...")
        files = collect_image_files(self.params.folder)
        if len(files) < 1:
            raise ValueError("\u81f3\u5c11\u9700\u8981\u4e00\u5f20\u56fe\u50cf\u3002")

        self.progress.emit(10)
        self.log.emit(f"\u627e\u5230 {len(files)} \u5f20\u56fe\u50cf\uff0c\u6b63\u5728\u8f7d\u5165\u6570\u636e\u7acb\u65b9\u4f53...")
        return load_intensity_cube(files, image_intensity_mode=self.params.image_intensity_mode)

    def _emit_analysis_progress(self, percent: int) -> None:
        """
        把底层分析进度映射到 GUI 进度条。

        当前 worker 把整个流程大致分成三段：
        - 0 ~ 35：文件收集、数据加载、采样位置解析
        - 35 ~ 90：真正的数值分析主体
        - 90 ~ 100：结果封装、发信号、收尾

        底层 `reconstruction.engine.analyze()` 的回调仍然使用 0~100。
        所以这里需要把它线性映射到 GUI 的 35~90 区间，进度条才会在分析过程中持续前进。
        """
        # 先把底层输入规整到 0~100，防止异常值把进度条拉出范围。
        clamped = max(0, min(int(percent), 100))
        # 线性映射：0 -> 35，100 -> 90。
        mapped = 35 + int(round(clamped * 55 / 100))
        # 为了保持进度条单调前进，只在新值更大时才发射信号。
        if mapped > self._last_analysis_progress:
            self._last_analysis_progress = mapped
            self.progress.emit(mapped)

    @Slot()
    def run(self) -> None:
        """worker 主执行函数，在子线程中被触发。"""
        try:
            # 每次新任务开始时，把“分析阶段最后进度”重置回分析起点。
            self._last_analysis_progress = 35
            self.progress.emit(0)
            cube = self._load_input_cube()
            full_cube = cube
            self.last_full_cube = full_cube if self.params.analysis_method == 'high2g-new' else None
            sample_positions = self._resolve_sample_positions(cube.shape[2])
            # 公共 K0 阶段已经确认过有效范围时，正式分析直接复用同一段帧；
            # 只有用户跳过公共 K0 或数据源变化导致没有缓存时，才重新检测。
            if self.params.analysis_method in ANTIVIB_MODES or self.params.analysis_method in {'sfv4', *BRIDGE_MODES, 'high2g-64', 'high2g-new', 'gfda_1', 'lg', 'lg_jpr_v02', 'gfda-metro', 'modelfit', 'originmodelfit'}:
                active_range = None
            elif self.params.analysis_method == 'gfda':
                # GFDA 需要包络两侧的直流与边界参考；保留全部真实采集帧。
                cube, sample_positions, active_range = apply_known_active_range(
                    cube, sample_positions, (1, cube.shape[-1]))
            elif self.params.active_range is not None:
                cube, sample_positions, active_range = apply_known_active_range(
                    cube,
                    sample_positions,
                    self.params.active_range,
                )
            else:
                left_expansion_frames = self.params.active_range_left_expansion_frames if self.params.expand_active_range else 0
                right_expansion_frames = self.params.active_range_right_expansion_frames if self.params.expand_active_range else 0
                cube, sample_positions, active_range = apply_active_range(
                    cube,
                    sample_positions,
                    left_expansion_frames=left_expansion_frames,
                    right_expansion_frames=right_expansion_frames,
                )
            if self.params.analysis_method == 'fda':
                # N沿用有效范围长度；M保留整次扫描，按逐像素峰帧提取N点。
                self.params.fda_config = replace(self.params.fda_config, window_length=cube.shape[-1])
                cube = full_cube
            if self.params.analysis_method in ANTIVIB_MODES:
                from app.reconstruction.antivib_workflow import spatial_sample
                cube = spatial_sample(cube, self.params.antivib_spatial_stride)
                self.log.emit(f'{ANTIVIB_MODES[self.params.analysis_method]}：空间采样间隔={self.params.antivib_spatial_stride}，'
                    f'原始尺寸={full_cube.shape}，计算尺寸={cube.shape}；保留全部时间帧，不插值回填。')
            self.last_cube = cube
            if active_range is None:
                self.params.active_range = None
                n = self.params.high2g_new_config.window_length(self.params.step_size,cube.shape[-1]) if self.params.analysis_method == 'high2g-new' else 64
                if self.params.analysis_method in ANTIVIB_MODES:
                    self.log.emit('Antivib使用完整扫描与冻结预设；独立时域后端和AS后端按名称分别执行。')
                elif self.params.analysis_method in BRIDGE_MODES:
                    scale = '全帧自动 K0' if not self.params.fixed_k0 else f'手动 K0={self.params.fixed_k0:g} rad/μm'
                    backend = '正在运行原生联合重建。' if self.params.analysis_method == CENTROID else '正在启动本机 MATLAB。'
                    self.log.emit(f'{BRIDGE_MODES[self.params.analysis_method]} 使用全部 {cube.shape[-1]} 帧，{scale}。{backend}')
                elif self.params.analysis_method == 'sfv4':
                    self.log.emit(f'SF-V4 使用全部 {cube.shape[-1]} 帧，在原生 {cube.shape[0]} × {cube.shape[1]} 像素上重建')
                elif self.params.analysis_method == 'lg_jpr_v02':
                    self.log.emit('LG-JPR v0.2使用完整扫描，固定冻结预设；公共相位不作为机械轨迹。')
                elif self.params.analysis_method == 'lg':
                    self.log.emit('LG使用全部原始帧；原参考网格审核共享谱和运动，最终逐像素全分辨率恢复。')
                elif self.params.analysis_method == 'gfda_1':
                    self.log.emit(_describe_gfda_1(self.params.gfda_1_config,
                        self.params.step_size, cube.shape[-1]))
                elif self.params.analysis_method in {'gfda-metro', 'modelfit', 'originmodelfit'}:
                    self.log.emit(describe_metro_window(self.params.analysis_method, self.params.step_size,
                        cube.shape[-1], self.params.metro_options))
                else:
                    self.log.emit(f"{self.params.analysis_method} 使用完整 {cube.shape[-1]} 帧固定两帧正差分定位；FFT窗口{n}帧，局部窗口不足无效。")
            else:
                self.params.active_range = (active_range.start_frame, active_range.end_frame)
                self.log.emit(
                    f"有效扫描范围：{active_range.start_frame}-{active_range.end_frame}，"
                    f"有效帧数={active_range.end_frame - active_range.start_frame + 1}，"
                    f"来源={active_range.reason}"
                )
            if sample_positions is not None:
                raise ValueError("Normal/High/High 2G 当前使用输入步长的均匀扫描；请关闭旧非均匀采样选项。")
            analysis_method = self.params.analysis_method
            actual_unwrap = ('原厂峰双向展开' if analysis_method == 'fda' else
                             'Metro左向右展开' if analysis_method == 'high2g-new' else self.params.unwrap_method)
            self.progress.emit(35)
            if analysis_method not in {'sfv4', *BRIDGE_MODES}:
                self.log.emit(
                    f"正在分析：拟合={self.params.fitting_method}，解包裹={actual_unwrap}，"
                    f"工作流={analysis_method}，窗函数={self.params.window_name}，补零={self.params.zero_padding_mode}"
                )
            result = analyze(
                cube=cube, step_um=self.params.step_size, mode=analysis_method,
                start_um=self.params.start_height+(0 if analysis_method == 'fda' or active_range is None else active_range.start_frame-1)*self.params.step_size,
                maximum=4095.0 if self.params.image_intensity_mode=="mono12_uint16" else 255.0,
                progress=self._emit_analysis_progress,
                unwrap_method=self.params.unwrap_method, window_size=self.params.window_size,
                common_k0=self.params.fixed_k0,
                gfda_calibration_path=self.params.gfda_calibration_path,
                fda_config=self.params.fda_config,
                high2g_new_config=self.params.high2g_new_config,
                high2g64_auto_band=self.params.high2g64_auto_band,
                metro_options=self.params.metro_options,
                gfda_1_config=self.params.gfda_1_config,
            )
            if analysis_method in ANTIVIB_MODES:
                result['antivib_spatial_stride'] = self.params.antivib_spatial_stride
                result['antivib_source_shape'] = full_cube.shape
            if active_range is not None:
                result["active_range"] = np.asarray([active_range.start_frame, active_range.end_frame], dtype=np.int32)
                result["active_ranges"] = np.asarray(active_range.ranges, dtype=np.int32)
                result["active_range_score"] = active_range.score.astype(np.float32)
            if analysis_method == 'fda':
                result['fda_total_frames'] = cube.shape[-1]
            analysis_result = AnalysisResult.from_mapping(result)
            self.progress.emit(90)
            if analysis_method in ANTIVIB_MODES:
                self.log.emit(f'{ANTIVIB_MODES[analysis_method]}分析完成，空间网格={cube.shape[:2]}，完整{cube.shape[2]}帧。')
            elif analysis_method in BRIDGE_MODES:
                state = '已收敛' if result['bridgev2_converged'] else '未收敛，' + result['bridgev2_termination']
                self.log.emit(f"{BRIDGE_MODES[analysis_method]} {state}，K0={result['k0_value']:.6f} rad/μm，"
                              f"有效高度 {np.isfinite(result['h_prime']).sum():,} 像素。")
                self.log.emit(_frame_summary(result['bridgev2_support']))
                check = result.get('bridgev2_fit', {}).get('orderCheck')
                if check:
                    pairs = '、'.join(f'{f}–{f+1}' for f in check['fromFrames'])
                    choice = '采用重新拟合结果' if check['accepted'] else '保留原解'
                    self.log.emit(f'条纹级次复核，第 {pairs} 帧，{choice}。')
                if result['bridgev2_bridged']:
                    self.log.emit('条纹分段，段间位置依赖输入步长。暗区位移无独立观测。')
            elif analysis_method == 'sfv4':
                self.log.emit(f"SF-V4 全图重建完成，有效像素 {result['sfv4_calibration']['finite_pixels']:,}")
                self.log.emit(_frame_summary(result['sfv4_support']))
            elif analysis_method == 'lg_jpr_v02':
                self.log.emit(f"LG-JPR v0.2分析完成，使用完整{cube.shape[2]}帧原始计数。")
            else:
                self.log.emit(f"分析完成，FFT长度={int(result.get('fft_length', cube.shape[2]))}。")
            self.finished.emit(analysis_result)
            self.progress.emit(100)
        except Exception as exc:
            self.failed.emit(str(exc))

    def export_text(self, result: AnalysisResult | dict[str, np.ndarray], output_dir: Path) -> dict[str, Path]:
        """导出默认文本结果集合。"""
        session = AnalysisSession(self.params)
        return session.export_text_results(result, output_dir)

    def export_text_selected(
        self,
        result: AnalysisResult | dict[str, np.ndarray],
        output_dir: Path,
        selected_keys: list[str],
    ) -> dict[str, Path]:
        """按指定键导出文本结果。"""
        session = AnalysisSession(self.params)
        return session.export_text_results(result, output_dir, selected_keys=selected_keys)

    def export_figures(self, result: AnalysisResult | dict[str, np.ndarray], output_dir: Path) -> dict[str, Path]:
        """导出默认图像结果集合。"""
        return save_paper_figures(result, output_dir)

    def export_figures_selected(
        self,
        result: AnalysisResult | dict[str, np.ndarray],
        output_dir: Path,
        selected_keys: list[str],
    ) -> dict[str, Path]:
        """按指定键导出图像结果。"""
        return save_paper_figures(result, output_dir, selected_keys=selected_keys)


class GlobalK0Worker(QObject):
    """全局 K0 自动估计 worker。"""

    progress = Signal(int)
    log = Signal(str)
    finished = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        folder: Path,
        step_size: float,
        candidate_ratio: float,
        window_name: str,
        window_alpha: float,
        zero_padding_mode: str,
        expand_active_range: bool = False,
        active_range_left_expansion_frames: int = 35,
        active_range_right_expansion_frames: int = 35,
        data_source: str = "image_folder",
        image_intensity_mode: str = "mono12_uint16",
        mat_path: Path | None = None,
        sampling_mode: str = "uniform",
        scan_log_path: Path | None = None,
        analysis_method: str = "normal",
        window_size: int = 3,
        fitting_method: str = "weighted",
        unwrap_method: str = "exe",
        gfda_calibration_path: Path | None = None,
        fda_config=None,
        high2g_new_config: High2GNewConfig | None = None,
        high2g64_auto_band: bool = True,
        metro_options: MetroOptions | None = None,
        gfda_1_config: Gfda1Config | None = None,
    ) -> None:
        super().__init__()
        self.folder = folder
        self.step_size = step_size
        self.candidate_ratio = candidate_ratio
        self.window_name = window_name
        self.window_alpha = window_alpha
        self.zero_padding_mode = zero_padding_mode
        self.expand_active_range = bool(expand_active_range)
        self.active_range_left_expansion_frames = int(active_range_left_expansion_frames)
        self.active_range_right_expansion_frames = int(active_range_right_expansion_frames)
        self.data_source = data_source
        self.image_intensity_mode = image_intensity_mode
        self.mat_path = mat_path
        self.sampling_mode = sampling_mode
        self.scan_log_path = scan_log_path
        self.analysis_method = analysis_method
        self.window_size = int(window_size)
        self.fitting_method = fitting_method
        self.unwrap_method = unwrap_method
        self.gfda_calibration_path = gfda_calibration_path
        from app.reconstruction.fda_config import FdaConfig
        self.fda_config = FdaConfig() if fda_config is None else fda_config
        self.high2g_new_config = high2g_new_config or High2GNewConfig()
        self.high2g64_auto_band = bool(high2g64_auto_band)
        self.metro_options = metro_options or MetroOptions()
        self.gfda_1_config = gfda_1_config or Gfda1Config()
        self.last_cube: np.ndarray | None = None


    def _resolve_sample_positions(self, sample_count: int) -> np.ndarray | None:
        """在非均匀采样模式下加载并校验 scan_log 位移数据。"""
        if self.analysis_method == CENTROID:
            return None
        if self.sampling_mode != "nonuniform":
            return None
        if self.scan_log_path is None:
            raise ValueError("Non-uniform sampling requires a scan_log.txt path.")
        positions = load_actual_positions_um(self.scan_log_path)
        if positions.shape[0] != sample_count:
            raise ValueError(
                f"Sample position count ({positions.shape[0]}) does not match image count ({sample_count})."
            )
        return positions

    def _load_input_cube(self) -> np.ndarray:
        """按数据来源加载 K0 估计所需的输入立方体。"""
        if self.data_source == "mat_file":
            if self.mat_path is None:
                raise ValueError("MAT data source requires a MAT file path.")
            self.progress.emit(15)
            self.log.emit(f"正在加载 MAT 数据: {self.mat_path.name}")
            cube = load_mat_intensity_cube(self.mat_path)
            self.log.emit(f"MAT 数据已加载，尺寸={cube.shape}")
            return cube

        self.log.emit("\u6b63\u5728\u6536\u96c6\u56fe\u50cf\u6587\u4ef6...")
        files = collect_image_files(self.folder)
        if len(files) < 1:
            raise ValueError("\u81f3\u5c11\u9700\u8981\u4e00\u5f20\u56fe\u50cf\u3002")

        self.progress.emit(15)
        self.log.emit(f"\u627e\u5230 {len(files)} \u5f20\u56fe\u50cf\uff0c\u6b63\u5728\u8f7d\u5165\u6570\u636e\u7acb\u65b9\u4f53...")
        return load_intensity_cube(files, image_intensity_mode=self.image_intensity_mode)

    @Slot()
    def run(self) -> None:
        """执行 K0 自动估计流程并通过信号回传结果。"""
        try:
            self.progress.emit(0)
            cube = self._load_input_cube()
            full_cube = cube
            sample_positions = self._resolve_sample_positions(cube.shape[2])
            left_expansion_frames = self.active_range_left_expansion_frames if self.expand_active_range else 0
            right_expansion_frames = self.active_range_right_expansion_frames if self.expand_active_range else 0
            if self.analysis_method in {*BRIDGE_MODES, 'high2g-64', 'high2g-new', 'gfda_1', 'lg', 'lg_jpr_v02', 'gfda-metro', 'modelfit', 'originmodelfit'}:
                active_range = None
            elif self.analysis_method == 'gfda':
                cube, sample_positions, active_range = apply_known_active_range(
                    cube, sample_positions, (1, cube.shape[-1]))
            else:
                cube, sample_positions, active_range = apply_active_range(
                    cube, sample_positions, left_expansion_frames=left_expansion_frames,
                    right_expansion_frames=right_expansion_frames)
            if self.analysis_method == 'fda':
                self.fda_config = replace(self.fda_config, window_length=cube.shape[-1])
                cube = full_cube
            self.last_cube = cube
            if active_range is None:
                n = self.high2g_new_config.window_length(self.step_size,cube.shape[-1]) if self.analysis_method == 'high2g-new' else 64
                band = 'Metro搜索频带及最多8点拟合' if self.analysis_method == 'high2g-new' else '自动连续功率带' if self.high2g64_auto_band else f'主峰左右各{self.window_size}点'
                if self.analysis_method in BRIDGE_MODES:
                    rule = '去底噪功率谱主瓣重心' if self.analysis_method == CENTROID else '有效像素插值峰均值'
                    self.log.emit(f'{BRIDGE_MODES[self.analysis_method]} 使用完整 {cube.shape[-1]} 帧的{rule}计算 K0。')
                elif self.analysis_method == 'lg_jpr_v02':
                    self.log.emit('LG-JPR v0.2预览内部初始化载频，完整原始帧保留。')
                elif self.analysis_method == 'lg':
                    self.log.emit('LG公共K0预览使用固定GFDA-1初始化；正式运行另执行LG审核。')
                elif self.analysis_method == 'gfda_1':
                    self.log.emit(_describe_gfda_1(self.gfda_1_config,
                        self.step_size, cube.shape[-1]))
                elif self.analysis_method in {'gfda-metro', 'modelfit', 'originmodelfit'}:
                    self.log.emit(describe_metro_window(self.analysis_method, self.step_size,
                        cube.shape[-1], self.metro_options))
                else:
                    self.log.emit(f"{self.analysis_method} 公共K0使用完整 {cube.shape[-1]} 帧差分定位后的{n}帧FFT及{band}。")
            else:
                self.log.emit(
                    f"公共 K0 使用有效扫描范围：{active_range.start_frame}-{active_range.end_frame}，"
                    f"有效帧数={active_range.end_frame - active_range.start_frame + 1}"
                )
            if sample_positions is not None:
                self.log.emit(f"公共 K0 已加载 {sample_positions.shape[0]} 个 scan_log 非均匀采样位置。")

            self.progress.emit(55)
            self.log.emit('正在按LG-JPR v0.2冻结参考策略学习初始载频...'
                if self.analysis_method == 'lg_jpr_v02' else "正在计算全部有效像素的公共 K0...")
            result = estimate_global_k0(
                intensity_data=cube,
                step_size=self.step_size,
                maximum_scan_value=4095.0 if self.image_intensity_mode=="mono12_uint16" else 255.0,
                unwrap_method=self.unwrap_method,
                window_size=self.window_size,
                progress=lambda percent: self.progress.emit(55+int(percent*.45)),
                window_name=self.window_name,
                window_alpha=self.window_alpha,
                zero_padding_mode=self.zero_padding_mode,
                sample_positions_um=sample_positions,
                analysis_method=self.analysis_method,
                gfda_calibration_path=self.gfda_calibration_path,
                fda_config=self.fda_config,
                high2g_new_config=self.high2g_new_config,
                high2g64_auto_band=self.high2g64_auto_band,
                metro_options=self.metro_options,
                gfda_1_config=self.gfda_1_config,
            )
            if active_range is not None:
                result["active_range"] = np.asarray([active_range.start_frame, active_range.end_frame], dtype=np.int32)
                result["active_ranges"] = np.asarray(active_range.ranges, dtype=np.int32)
                result["active_range_score"] = active_range.score.astype(np.float32)
            self.progress.emit(90)
            self.log.emit(f"\u5168\u5c40 K0 \u4f30\u8ba1\u5b8c\u6210\uff0cFFT长度={int(result.get('fft_length', cube.shape[2]))}\u3002")
            self.finished.emit(result)
            self.progress.emit(100)
        except Exception as exc:
            self.failed.emit(str(exc))


class UpdateCheckWorker(QObject):
    """在线更新检查 worker。"""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, current_version: str) -> None:
        super().__init__()
        self.current_version = current_version

    @Slot()
    def run(self) -> None:
        """查询 GitHub Releases 最新版本。"""
        try:
            self.finished.emit(check_latest_update(self.current_version))
        except Exception as exc:
            self.failed.emit(str(exc))


class UpdateDownloadWorker(QObject):
    """更新包下载 worker。"""

    progress = Signal(int)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, update_info: UpdateInfo) -> None:
        super().__init__()
        self.update_info = update_info

    @Slot()
    def run(self) -> None:
        """下载或复用已缓存的安装包。"""
        try:
            self.finished.emit(download_update(self.update_info, self.progress.emit))
        except Exception as exc:
            self.failed.emit(str(exc))
