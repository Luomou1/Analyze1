from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from app.core.result_model import AnalysisResult
from app.reconstruction.antivib_config import ANTIVIB_MODES
from app.reconstruction.bridge_config import BRIDGE_MODES

_DEFAULT_PAPER_EXPORT_KEYS = ("heightMap_prime_2d", "h_prime_3d")
TAU = 2.0 * np.pi


def _apply_paper_style() -> None:
    plt.style.use("seaborn-v0_8-white")
    plt.rcParams.update(
        {
            "font.family": ["Times New Roman", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _phase_to_cycles(values: np.ndarray) -> np.ndarray:
    """把相位量纲数组从 rad 统一换算到 cycles。"""
    return (np.asarray(values, dtype=np.float32) / TAU).astype(np.float32)


def _h_prime_title_suffix(result: AnalysisResult) -> str:
    """根据当前工作流决定 h_prime 图题后缀。"""
    method = str(result.extras.get("analysis_method", "normal"))
    if method == 'sfv4':
        return 'SF-V4 原生高度'
    if method in BRIDGE_MODES:
        return BRIDGE_MODES[method] + ' 原生高度'
    if method in ANTIVIB_MODES:
        return f'{ANTIVIB_MODES[method]}高度（空间间隔{result.extras.get("antivib_spatial_stride", 1)}）'
    return {"normal": "Normal斜率高度", "high": "High最终高度", "high1g": "High1G级次校正高度", "high2g": "High 2G最终高度", "high2g-new": "high2g-new最终高度", "high2g-64": "High2G-64最终高度", "fda": "普通FDA最终高度", "gfda": "GFDA抗振高度", "gfda_1": "GFDA-1抗振高度", "lg": "LG共享互谱高度", "lg_jpr_v02": "LG-JPR v0.2高度", "gfda-metro": "GFDA-Metro抗振高度", "modelfit": "ModelFit模型高度", "originmodelfit": "originmodelfit模型高度"}[method]


@plt.rc_context()
def save_paper_figures(
    result: AnalysisResult | Mapping[str, Any],
    output_dir: Path,
    selected_keys: list[str] | None = None,
    *,
    bridge_options: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    _apply_paper_style()
    analysis_result = AnalysisResult.coerce(result)
    h_prime_suffix = _h_prime_title_suffix(analysis_result)
    figure_paths: dict[str, Path] = {}
    keys_to_export = set(_DEFAULT_PAPER_EXPORT_KEYS if selected_keys is None else selected_keys)
    method = analysis_result.extras.get('analysis_method')
    suffix = f'-{method}' if method in BRIDGE_MODES else ''
    if method in BRIDGE_MODES:
        if selected_keys is None:
            keys_to_export = {'h_prime_2d', 'h_prime_3d'}
        else:
            allowed = {'h_prime_2d', 'heightMap_prime_2d', 'h_prime_3d'}
            if analysis_result.extras.get('bridgev2_backend') == 'python':
                from app.plotting.bridge_diagnostics import CONVERGENCE, FIGURE_LABELS, TRAJECTORY, draw_bridge_figure
                from app.plotting.bridge_panels import ALIGNMENT, UPDATES
                options = bridge_options or {}
                for key in FIGURE_LABELS:
                    if key in keys_to_export:
                        rows = len(options.get("traces", ())) if key == TRAJECTORY else 1
                        if key in (ALIGNMENT, UPDATES, CONVERGENCE):
                            rows = 3
                        figure = Figure(figsize=(9.4, max(5.8, 2.05 * rows + .9)), layout="constrained")
                        draw_bridge_figure(figure, key, analysis_result, **options)
                        path = output_dir / f"{key}{suffix}.png"
                        figure.savefig(path, dpi=300)
                        figure_paths[key] = path
            keys_to_export.intersection_update(allowed)

    if "h_2d" in keys_to_export:
        fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=240)
        image = ax.imshow(analysis_result.h, cmap="viridis", origin="lower", aspect="auto")
        ax.set_title(f"h 二维图（{analysis_result.extras.get('height_role', '斜率高度')}）")
        ax.set_xlabel("X（像素）")
        ax.set_ylabel("Y（像素）")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        path_2d = output_dir / "h_2d.png"
        fig.savefig(path_2d, bbox_inches="tight")
        plt.close(fig)
        figure_paths["h_2d"] = path_2d

    if "h_prime_2d" in keys_to_export:
        fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=240)
        image = ax.imshow(analysis_result.h_prime, cmap="viridis", origin="lower", aspect="auto")
        ax.set_title(f"h_prime 二维图（{h_prime_suffix}）")
        ax.set_xlabel("X（像素）")
        ax.set_ylabel("Y（像素）")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        path_2d = output_dir / f"h_prime_2d{suffix}.png"
        fig.savefig(path_2d, bbox_inches="tight")
        plt.close(fig)
        figure_paths["h_prime_2d"] = path_2d

    if "heightMap_prime_2d" in keys_to_export:
        fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=240)
        image = ax.imshow(analysis_result.h_prime, cmap="viridis", origin="lower", aspect="auto")
        ax.set_title(f"h_prime 二维图（{h_prime_suffix}）")
        ax.set_xlabel("X（像素）")
        ax.set_ylabel("Y（像素）")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        path_2d = output_dir / f"heightMap_prime_2d{suffix}.png"
        fig.savefig(path_2d, bbox_inches="tight")
        plt.close(fig)
        figure_paths["heightMap_prime_2d"] = path_2d

    if "phi0_2d" in keys_to_export:
        fig, ax = plt.subplots(figsize=(6.4, 5.0), dpi=240)
        image = ax.imshow(_phase_to_cycles(analysis_result.phi0), cmap="viridis", origin="lower", aspect="auto")
        ax.set_title('模型拟合相位 (cycles)' if analysis_result.extras.get('model_applied') else 'Phase Profile 2D (cycles)')
        ax.set_xlabel("X（像素）")
        ax.set_ylabel("Y（像素）")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Phase (cycles)")
        path_2d = output_dir / "phi0_2d.png"
        fig.savefig(path_2d, bbox_inches="tight")
        plt.close(fig)
        figure_paths["phi0_2d"] = path_2d

    if {"h_prime_3d", "comparison_3d"} & keys_to_export:
        fig = plt.figure(figsize=(7.0, 5.2), dpi=240)
        ax = fig.add_subplot(111, projection="3d")
        y_coords = np.arange(analysis_result.h.shape[0])
        x_coords = np.arange(analysis_result.h.shape[1])
        xx, yy = np.meshgrid(x_coords, y_coords)
        ax.plot_surface(xx, yy, analysis_result.h_prime, cmap="viridis", linewidth=0, antialiased=True)
        ax.set_title(f"h_prime 三维图（{h_prime_suffix}）")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("高度（nm）")
        path_3d = output_dir / f"h_prime_3d{suffix}.png"
        fig.savefig(path_3d, bbox_inches="tight")
        plt.close(fig)
        figure_paths["h_prime_3d"] = path_3d
        if "comparison_3d" in keys_to_export:
            figure_paths["comparison_3d"] = path_3d

    if analysis_result.extras.get('analysis_method') in ANTIVIB_MODES:
        # 四个并列算法导出到同一目录时保留各自工件，文件名也记录空间网格。
        method = analysis_result.extras['analysis_method']
        stride = analysis_result.extras.get('antivib_spatial_stride', 1)
        renamed = {}
        for key, path in figure_paths.items():
            if path not in renamed:
                target = path.with_name(f'{path.stem}-{method}-stride{stride}{path.suffix}')
                path.replace(target)
                renamed[path] = target
            figure_paths[key] = renamed[path]
        from app.reconstruction.antivib_export import export_metadata
        from types import SimpleNamespace
        export_metadata(analysis_result, SimpleNamespace(analysis_method=method, antivib_spatial_stride=stride), output_dir)
    return figure_paths


