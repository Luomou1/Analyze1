from __future__ import annotations
"""分析会话与导出模块。

定义：
- AnalysisParams：一次分析任务的参数快照
- AnalysisSession：基于参数执行结果导出
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from app.core.result_model import AnalysisResult
from app.reconstruction.bridge_config import BRIDGE_MODES
from app.reconstruction.fda_config import FdaConfig
from app.reconstruction.gfda_1_config import Gfda1Config
from app.reconstruction.high2g_new_config import High2GNewConfig
from app.reconstruction.metro_options import MetroOptions


@dataclass(slots=True)
class AnalysisParams:
    """分析参数数据结构，供 GUI 到 worker 的参数传递使用。"""

    folder: Path
    start_height: float
    step_size: float
    fixed_k0: float | None
    window_size: int
    fitting_method: str
    unwrap_method: str
    window_name: str = "none"
    window_alpha: float = 0.5
    zero_padding_mode: str = "none"
    data_source: str = "image_folder"
    image_intensity_mode: str = "mono12_uint16"
    mat_path: Path | None = None
    analysis_method: str = "normal"
    sampling_mode: str = "uniform"
    scan_log_path: Path | None = None
    sample_positions_um: np.ndarray | None = None
    active_range: tuple[int, int] | None = None
    expand_active_range: bool = False
    active_range_left_expansion_frames: int = 35
    active_range_right_expansion_frames: int = 35
    gfda_calibration_path: Path | None = None
    fda_config: FdaConfig = FdaConfig()
    high2g_new_config: High2GNewConfig = High2GNewConfig()
    high2g64_auto_band: bool = True
    metro_options: MetroOptions = MetroOptions()
    gfda_1_config: Gfda1Config = Gfda1Config()
    antivib_spatial_stride: int = 32


@dataclass(slots=True)
class AnalysisSession:
    """分析会话对象，封装导出策略。"""

    params: AnalysisParams

    def text_export_filename(self, result: AnalysisResult, key: str) -> str:
        """以结果实际使用的方法生成文本默认文件名。"""
        # 旧结果若未保存方法，使用与结果一起保留的分析参数快照。
        method = result.extras.get("analysis_method", self.params.analysis_method)
        return f"{key}-{method}.txt"

    def export_text_results(
        self,
        result: AnalysisResult | Mapping[str, Any],
        output_dir: Path,
        selected_keys: list[str] | None = None,
        target_paths: Mapping[str, Path] | None = None,
    ) -> dict[str, Path]:
        """把核心结果按约定键导出为制表符分隔文本。"""
        analysis_result = AnalysisResult.coerce(result)
        from app.reconstruction.antivib_config import ANTIVIB_MODES
        is_antivib = analysis_result.extras.get('analysis_method', self.params.analysis_method) in ANTIVIB_MODES
        supported_keys = (
            "h",
            "h_prime",
            "phi0",
            "scan_positions_raw_um",
            "scan_positions_used_um",
            "scan_positions_monotone_um",
            "scan_step_raw_um",
            "scan_step_used_um",
            "scan_step_monotone_um",
            "scan_step_reversal_mask",
            "scan_position_correction_um",
            "scan_step_confidence",
            "scan_phase_estimated_rad",
            "scan_positions_estimated_raw_um",
            "scan_positions_adaptive_correction_um",
        )
        alias = {
            "heightMap": "h",
            "heightMap_prime": "h_prime",
            "phi0_map": "phi0",
        }
        output_paths: dict[str, Path] = {}
        output_dir.mkdir(parents=True, exist_ok=True)
        if is_antivib:
            from app.reconstruction.antivib_export import export_metadata
            export_metadata(analysis_result, self.params, output_dir)
        # 未指定导出键时，沿用受支持的结果集合。
        requested_keys = list(supported_keys) if selected_keys is None else list(selected_keys)
        if (is_antivib or analysis_result.extras.get('analysis_method') in {'sfv4', *BRIDGE_MODES}) and selected_keys is None:
            requested_keys = ['h_prime', 'scan_positions_raw_um', 'scan_positions_used_um',
                              'scan_step_used_um', 'scan_position_correction_um']
        exports = analysis_result.text_exports()
        for requested_key in requested_keys:
            key = alias.get(requested_key, requested_key)
            if key not in supported_keys:
                raise KeyError(f"Unsupported export key: {requested_key}")
            # 允许 GUI 在导出前逐个收集用户自定义文件名；若未提供，就退回默认命名。
            if target_paths is not None and requested_key in target_paths:
                path = Path(target_paths[requested_key])
            elif target_paths is not None and key in target_paths:
                path = Path(target_paths[key])
            else:
                filename = self.text_export_filename(analysis_result, key)
                path = output_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            if key in exports:
                export_values = exports[key]
            elif key in analysis_result.extras:
                export_values = np.atleast_1d(np.asarray(analysis_result.extras[key]))
            else:
                raise KeyError(f"Result does not contain export key: {requested_key}")
            np.savetxt(path, export_values, delimiter="\t")
            output_paths[requested_key] = path
        return output_paths
