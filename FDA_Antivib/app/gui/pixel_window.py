from __future__ import annotations
"""单像素分析可视化窗口。

该窗口用于展示用户点击某个像素后得到的完整频谱与相位诊断图，
是主窗口中的热图读数功能的下游详情页。
"""

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QMainWindow, QVBoxLayout, QWidget, QHBoxLayout, QSpinBox

from app.gui.mpl_font import configure_matplotlib_fonts
from app.gui.pixel_spectrum import draw_pixel_spectrum

FONT_PROP = configure_matplotlib_fonts()
TAU = 2.0 * np.pi


def _set_data_xlim_from_zero(axes, x_values: np.ndarray) -> None:
    """让数据横轴从 0 延伸到最后的数据坐标，不保留 Matplotlib 自动边距。"""
    values = np.asarray(x_values, dtype=np.float64)
    finite_values = values[np.isfinite(values)]
    upper = float(np.max(finite_values)) if finite_values.size else 1.0
    axes.set_xlim(0.0, max(upper, 1e-9))


class PixelAnalysisWindow(QMainWindow):
    """承载单像素信号与频谱分析图组的独立窗口。"""

    coordinates_changed = Signal(str, int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("\u50cf\u7d20\u5206\u6790")
        self.setWindowFlag(Qt.Tool, True)
        self._layer_name = "h_prime"
        self._build_ui()

    def _build_ui(self) -> None:
        """初始化窗口布局和 5 个核心子图坐标轴。"""
        root = QWidget()
        layout = QVBoxLayout(root)
        self.setCentralWidget(root)

        self.header_label = QLabel("\u8bf7\u9009\u62e9\u4e00\u4e2a\u50cf\u7d20\u70b9")
        layout.addWidget(self.header_label)
        coordinates = QHBoxLayout()
        self.x_coordinate = QSpinBox()
        self.y_coordinate = QSpinBox()
        for label, control in (("X（列，从0开始）", self.x_coordinate), ("Y（行，从0开始）", self.y_coordinate)):
            coordinates.addWidget(QLabel(label))
            control.setRange(0, 0)
            control.setKeyboardTracking(False)
            control.setEnabled(False)
            coordinates.addWidget(control)
            control.valueChanged.connect(self._request_coordinates)
        coordinates.addStretch()
        layout.addLayout(coordinates)

        # 弹窗首次刷新时可能尚未真正显示，手动布局比 constrained_layout
        # 更适合嵌入式 Qt 画布，避免零尺寸 canvas 触发布局警告。
        self.figure = Figure(figsize=(12, 10), dpi=100, constrained_layout=False)
        self.figure.subplots_adjust(left=0.08, right=0.97, bottom=0.06, top=0.94, hspace=0.48, wspace=0.30)
        gridspec = self.figure.add_gridspec(3, 2)
        self.raw_axes = self.figure.add_subplot(gridspec[0, 0])
        self.dc_axes = self.figure.add_subplot(gridspec[0, 1])
        self.amp_axes = self.figure.add_subplot(gridspec[1, 0])
        self.phase_raw_axes = self.figure.add_subplot(gridspec[1, 1])
        self.phase_unwrapped_axes = self.figure.add_subplot(gridspec[2, :])
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

    def set_image_shape(self, height: int, width: int) -> None:
        """坐标范围随当前数据更新，设置时不触发重新分析。"""
        for control, size in ((self.x_coordinate, width), (self.y_coordinate, height)):
            control.blockSignals(True)
            control.setRange(0, max(0, size - 1))
            control.setEnabled(size > 0)
            control.blockSignals(False)

    def _request_coordinates(self) -> None:
        self.coordinates_changed.emit(self._layer_name, self.x_coordinate.value(), self.y_coordinate.value())

    def update_analysis(self, payload: dict, layer_name: str, fitting_method: str, unwrap_method: str,
                        *, gfda_applied: bool = False) -> None:
        """用新像素分析结果刷新整套图形与标题说明。"""
        self._layer_name = layer_name
        for control, key in ((self.x_coordinate, "x"), (self.y_coordinate, "y")):
            control.blockSignals(True)
            control.setValue(int(payload[key]))
            control.blockSignals(False)
        self.header_label.setText(
            f"\u56fe\u5c42: {layer_name} | x={payload['x']}, y={payload['y']} | "
            f"\u62df\u5408={fitting_method} | \u89e3\u5305\u88f9={unwrap_method}"
        )
        if payload.get('analysis_method') == 'lg':
            self.header_label.setText(self.header_label.text()+' | LG | '+payload['lg_scope'])
        is_high2g64 = payload.get('analysis_method') == 'high2g-64'
        is_high2g_new = payload.get('analysis_method') == 'high2g-new'
        is_gfda1 = payload.get('analysis_method') == 'gfda_1'
        has_difference = is_high2g64 or is_high2g_new
        if is_gfda1:
            scope = '局部窗口' if payload['gfda_1_spectrum_mode'] == 'local' else '完整扫描'
            detail = (f"帧 {payload['window_start_frame']}–{payload['window_end_frame']}"
                      if len(payload['signal_x']) else '窗口不足')
            if len(payload['signal_x']) and not payload['fit_valid']:
                detail += '，频谱拟合无效'
            self.header_label.setText(self.header_label.text()+
                f" | GFDA-1 {payload['gfda_1_frontend']} | {scope} {payload['fft_length']}帧 | {detail}")
        if has_difference:
            name='high2g-new' if payload.get('analysis_method') == 'high2g-new' else 'High2G-64'
            status = int(payload['peak_status'])
            reasons = [name for flag, name in ((1, '窗口不足'), (2, '无正向差分'),
                       (4, '饱和'), (8, '功率峰未超过门限'), (16, '连续合格频点不足3个'),
                       (32, '频谱拟合失败')) if status & flag]
            if not reasons and not payload['fit_valid']:
                reasons = ['频谱功率或相位拟合不满足条件']
            window_text = (f"帧 {payload['window_start_frame']}-{payload['window_end_frame']}"
                           if len(payload['sample_frames']) else f"无连续{payload['fft_length']}帧窗口")
            if is_high2g_new:
                window_text += f"，{payload['fft_length']}点FFT"
                window_text += f"，检测bin{payload['detected_band_start']}～{payload['detected_band_end']}，拟合{payload['fit_point_count']}点"
            elif is_high2g64:
                window_text += ('，自动连续功率带' if payload.get('automatic_power_band',True) else
                                f"，左右各{payload['frequency_window_size']}点")
            if reasons:
                window_text += ' | 无效：'+ '、'.join(reasons)
            quantum = float(payload.get('difference_quantum',0.))
            contrast_label = f'量化Cmax（步距{quantum:g}）' if quantum else '原始差分Cmax'
            self.header_label.setText(self.header_label.text()+
                f" | {name} 差分峰帧={payload['difference_peak_frame']}"
                f"，间隔={payload['difference_lag_frames']}帧"
                f"，{contrast_label}={payload['difference_max']:.6g} | {window_text}")
        phase_unwrapped_cycles = np.asarray(payload["phase_unwrapped_y"], dtype=np.float32) / TAU
        fit_phase_cycles = np.asarray(payload.get("fit_phase_y"), dtype=np.float32) / TAU if payload.get("fit_phase_y") is not None else None
        fit_mask_phase_cycles = (
            np.asarray(payload.get("fit_mask_phase_y"), dtype=np.float32) / TAU
            if payload.get("fit_mask_phase_y") is not None
            else None
        )

        self.raw_axes.clear()
        self.raw_axes.plot(payload['signal_x'], payload['signal_raw_y'], color="#1f77b4", linewidth=1.2)
        if payload.get('lg_prediction') is not None:
            self.raw_axes.plot(payload['signal_x'],payload['lg_prediction'],color='#d97706',
                               linewidth=1.,label='LG共享谱模型')
            self.raw_axes.legend(prop=FONT_PROP)
        if has_difference or is_gfda1:
            self.raw_axes.plot(payload['full_signal_x'], payload['full_signal_y'], color='#9a9a9a',
                               linewidth=.7, zorder=0)
            if len(payload['signal_x']):
                self.raw_axes.axvspan(payload['signal_x'][0], payload['signal_x'][-1], color='#1f77b4', alpha=.12)
        self.raw_axes.set_title("相干剖面", fontproperties=FONT_PROP)
        self.raw_axes.set_xlabel("\u626b\u63cf\u4f4d\u7f6e z (um)", fontproperties=FONT_PROP)
        self.raw_axes.set_ylabel("强度 (a.u.)", fontproperties=FONT_PROP)
        display_x = payload['full_signal_x'] if has_difference or is_gfda1 else payload['signal_x']
        self.raw_axes.set_xlim(float(display_x[0]), float(display_x[-1]))

        self.dc_axes.clear()
        self.dc_axes.plot(payload['signal_x'], payload['signal_dc_y'], color="#d94841", linewidth=1.2, label=f"{payload['fft_length']}帧去DC强度" if has_difference else None)
        self.dc_axes.set_title("相干剖面（已去除 DC）", fontproperties=FONT_PROP)
        if has_difference:
            self.dc_axes.plot(payload['full_signal_x'], payload['difference_y'], color='#237d4a', linewidth=1.2, label='固定两帧有符号差分')
            self.dc_axes.set_title(f"完整扫描两帧差分与{payload['fft_length']}帧条纹", fontproperties=FONT_PROP)
            peak_frame = int(payload['difference_peak_frame'])
            peak_position = payload['full_signal_x'][peak_frame-1] if is_high2g_new and peak_frame > 0 else payload['reference_origin_um']
            self.dc_axes.axvline(peak_position, color='#237d4a', linestyle='--', linewidth=.9)
            self.dc_axes.legend(prop=FONT_PROP, fontsize='small')
        self.dc_axes.set_xlabel("\u626b\u63cf\u4f4d\u7f6e z (um)", fontproperties=FONT_PROP)
        self.dc_axes.set_ylabel("强度 (a.u.)", fontproperties=FONT_PROP)
        self.dc_axes.set_xlim(float(display_x[0]), float(display_x[-1]))

        full_gfda = gfda_applied or is_gfda1
        amplitude_title = '完整频谱（去 DC）' if full_gfda else '振幅频谱（去 DC）'
        if is_gfda1:
            amplitude_title = f"{scope}完整频谱（{payload['fft_length']}帧）"
        draw_pixel_spectrum(self.amp_axes, self.phase_raw_axes, payload, FONT_PROP,
                            full_gfda=full_gfda, amplitude_title=amplitude_title)

        self.phase_unwrapped_axes.clear()
        if unwrap_method == "global":
            self.phase_unwrapped_axes.plot(
                payload["k_x"],
                phase_unwrapped_cycles,
                color="#d94841",
                linewidth=1.2,
            )
            if "fit_mask_k_x" in payload and fit_mask_phase_cycles is not None:
                self.phase_unwrapped_axes.scatter(
                    payload["fit_mask_k_x"],
                    fit_mask_phase_cycles,
                    color="#1f77b4",
                    s=18,
                    zorder=3,
                    label="拟合区间",
                )
            if "fit_k_x" in payload and fit_phase_cycles is not None:
                self.phase_unwrapped_axes.plot(
                    payload["fit_k_x"],
                    fit_phase_cycles,
                    color="black",
                    linewidth=1.4,
                    linestyle="--",
                    label="拟合曲线",
                )
        else:
            fit_k_x = payload.get("fit_k_x")
            fit_phase_y = fit_phase_cycles
            fit_mask_k_x = payload.get("fit_mask_k_x")
            fit_mask_phase_y = fit_mask_phase_cycles
            if fit_mask_k_x is not None and fit_mask_phase_y is not None:
                self.phase_unwrapped_axes.scatter(
                    fit_mask_k_x,
                    fit_mask_phase_y,
                    color="black",
                    s=42,
                    zorder=3,
                    label="Unwrapped Phase",
                )
            if fit_k_x is not None and fit_phase_y is not None:
                self.phase_unwrapped_axes.plot(
                    fit_k_x,
                    fit_phase_y,
                    color="red",
                    linewidth=1.6,
                    linestyle="-",
                    label="Best-fit-line",
                )
            self.phase_unwrapped_axes.axvline(
                payload["k0_x"],
                color="#ff6b6b",
                linewidth=1.4,
                linestyle="--",
                label="K0",
            )
            if fit_k_x is not None and fit_phase_y is not None and len(fit_k_x) >= 2:
                slope = float(np.polyfit(fit_k_x, fit_phase_y, deg=1)[0])
                self.phase_unwrapped_axes.text(
                    0.60,
                    0.12,
                    f"加权拟合斜率 = {slope:.6f} cycles/(rad/um)",
                    transform=self.phase_unwrapped_axes.transAxes,
                    color="red",
                    fontsize=12,
                    bbox={"facecolor": "white", "edgecolor": "black", "alpha": 0.9},
                )
                p_min = float(min(np.min(fit_mask_phase_y), np.min(fit_phase_y)))
                p_max = float(max(np.max(fit_mask_phase_y), np.max(fit_phase_y)))
                p_span = max(1e-6, p_max - p_min)
                self.phase_unwrapped_axes.set_ylim(p_min - 0.15 * p_span, p_max + 0.15 * p_span)
        fit_points=np.asarray(payload.get("fit_k_x", []))
        detail=(f"有效带展开与直线拟合：{fit_points.size} 点，k={fit_points[0]:.3f}–{fit_points[-1]:.3f} rad/um"
                if fit_points.size else "有效带展开与直线拟合：无有效点")
        self.phase_unwrapped_axes.set_title(detail, fontproperties=FONT_PROP)
        self.phase_unwrapped_axes.set_xlabel("\u6ce2\u6570 k (rad/um)", fontproperties=FONT_PROP)
        self.phase_unwrapped_axes.set_ylabel("相位 (cycles)", fontproperties=FONT_PROP)
        valid_k = np.asarray(payload.get("fit_k_x", []))
        if valid_k.size > 1:
            margin = (valid_k[-1] - valid_k[0]) * .1
            self.phase_unwrapped_axes.set_xlim(valid_k[0]-margin, valid_k[-1]+margin)
        else:
            _set_data_xlim_from_zero(self.phase_unwrapped_axes, payload["k_x"])
            self.phase_unwrapped_axes.text(.5, .5, "当前像素无有效拟合频段", ha="center", transform=self.phase_unwrapped_axes.transAxes)
        self.toolbar.update()
        if len(self.phase_unwrapped_axes.lines) > 1 or len(self.phase_unwrapped_axes.collections) > 0:
            self.phase_unwrapped_axes.legend(prop=FONT_PROP, loc="best")

        self.canvas.draw_idle()
