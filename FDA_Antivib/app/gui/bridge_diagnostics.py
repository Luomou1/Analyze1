"""为重心版当前结果绘图，并保留用户选入的振动工况轨迹。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton,
    QScrollArea, QVBoxLayout, QWidget,
)

from app.gui.mpl_canvas import TabFigureCanvas
from app.gui.mpl_font import configure_matplotlib_fonts
from app.reconstruction.bridge_config import INTERVAL_MODES
from app.plotting.bridge_panels import ALIGNMENT, ORDER, PANEL_LABELS, UPDATES, panel_status
from app.plotting.bridge_profiles import WAVEFORM, EXTENSION, VALIDATION, fit_runs
from app.plotting.bridge_diagnostics import (
    CONVERGENCE, FIGURE_LABELS, SPECTRUM, TRAJECTORY, Trajectory, draw_bridge_figure,
)


class _ViewToolbar(NavigationToolbar2QT):
    """本页只负责浏览，用户在主窗口的“导出图片”中选择保存内容。"""
    toolitems = tuple(item for item in NavigationToolbar2QT.toolitems if item[-1] != "save_figure")


class BridgeDiagnosticsTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        configure_matplotlib_fonts()
        self._result = None
        self._current = None
        self._saved = {}
        self._figure = Figure(figsize=(10, 6), layout="constrained")
        self.canvas = TabFigureCanvas(self._figure)
        self.figure_select = QComboBox()
        self.figure_select.setAccessibleName("重心版诊断图")
        for key, label in FIGURE_LABELS.items():
            self.figure_select.addItem(label, key)
        self.reference_select = QComboBox()
        self.reference_select.setAccessibleName("参考块")
        self.truth_button = QPushButton("导入仿真位置真值")
        self.truth_button.setToolTip("按原帧顺序提供位置（nm），可选第二列为有效帧标记 0 或 1。仅用于作图与评分。")
        self.reset_truth_button = QPushButton("移除真值")
        self.add_button = QPushButton("加入工况对照")
        self.clear_button = QPushButton("清空工况对照")
        self._status = QLabel()
        self._status.setWordWrap(True)
        controls = QHBoxLayout()
        for widget in (self.figure_select, self.reference_select, self.truth_button, self.reset_truth_button,
                       self.add_button, self.clear_button):
            controls.addWidget(widget)
        controls.addStretch()
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        self.toolbar = _ViewToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.canvas)
        layout.addWidget(self.scroll, 1)
        footer = QHBoxLayout()
        footer.addWidget(self._status, 1)
        self.origin_button = QPushButton("导出 Origin 工程")
        self.origin_button.setToolTip("保存扫描路线和全部诊断图，沿用当前参考块与工况对照（.opju）")
        footer.addWidget(self.origin_button)
        layout.addLayout(footer)
        self.figure_select.currentIndexChanged.connect(self._draw)
        self.reference_select.currentIndexChanged.connect(self._draw)
        self.truth_button.clicked.connect(self._load_truth)
        self.reset_truth_button.clicked.connect(self._reset_truth)
        self.add_button.clicked.connect(self._add)
        self.clear_button.clicked.connect(self._clear)
        self._draw()

    def set_result(self, result, label):
        self._result = result
        improved = result.extras.get("analysis_method") in INTERVAL_MODES
        self.figure_select.setItemText(self.figure_select.findData(ORDER),
            "初始化与联合优化对比" if improved else PANEL_LABELS[ORDER])
        # 不同工况常使用相同的 round_01 目录。新输入不能覆盖已加入的曲线。
        distinct = label
        serial = 2
        while distinct in self._saved:
            distinct = f"{label} ({serial})"
            serial += 1
        self._current = Trajectory.from_result(result, distinct)
        self.reference_select.blockSignals(True)
        self.reference_select.clear()
        for row, col in result.extras["bridgev2_waveforms"]["coordinates"] + 1:
            self.reference_select.addItem(f"参考块 R{row} C{col}")
        self.reference_select.blockSignals(False)
        self._draw()

    def _load_truth(self):
        if self._current is None:
            return
        path, _ = QFileDialog.getOpenFileName(self, "导入仿真位置（nm），可选第二列为有效帧 0/1",
                                             "", "数值文本 (*.txt *.csv *.tsv)")
        if not path:
            return
        try:
            with Path(path).open(encoding="utf-8-sig") as stream:
                first = next((line for line in stream if line.strip() and not line.lstrip().startswith("#")), "")
                stream.seek(0)
                data = np.loadtxt(stream, ndmin=2, delimiter="," if "," in first else None)
            if data.shape[1] not in (1, 2):
                raise ValueError("每行填写位置（nm），并可另附一列有效标记 0/1。")
            effective = data[:, 1] if data.shape[1] == 2 else None
            self._set_current(self._current.with_truth(data[:, 0], effective))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "无法导入仿真真值", str(error))

    def _reset_truth(self):
        self._set_current(replace(self._current, truth_nm=None, effective=None))

    def _set_current(self, trace):
        if self._saved.get(self._current.label) is self._current:
            self._saved[trace.label] = trace
        self._current = trace
        self._draw()

    def figure_options(self):
        """手动保存图片时沿用屏幕上的工况、真值和参考块。"""
        traces = list(self._saved.values())
        if self._current is not None and self._saved.get(self._current.label) is not self._current:
            traces.append(self._current)
        return {"reference": max(0, self.reference_select.currentIndex()), "traces": traces}

    def _add(self):
        if self._current is None:
            return
        label, accepted = QInputDialog.getText(
            self, "加入工况对照", "振动条件或采集组名", text=self._current.label)
        label = label.strip()
        if accepted and label:
            if label in self._saved:
                QMessageBox.information(self, "已有同名工况", "请用名称区分不同工况或不同轮次。")
                return
            self._current = replace(self._current, label=label)
            self._saved[label] = self._current
            self._draw()

    def _clear(self):
        self._saved.clear()
        self._draw()

    def _draw(self):
        kind = self.figure_select.currentData()
        is_trajectory = kind == TRAJECTORY
        self.reference_select.setVisible(kind in (SPECTRUM, WAVEFORM) and self.reference_select.count() > 1)
        for button in (self.truth_button, self.add_button, self.clear_button):
            button.setVisible(is_trajectory)
        self.reset_truth_button.setVisible(
            is_trajectory and self._current is not None and self._current.truth_nm is not None)
        self.truth_button.setEnabled(self._current is not None)
        self.add_button.setEnabled(self._current is not None and self._current.label not in self._saved)
        self.clear_button.setEnabled(bool(self._saved))
        self.origin_button.setEnabled(self._current is not None)
        if self._result is None:
            self._status.setText("完成重心版重建后可查看诊断图。")
            return
        options = self.figure_options()
        traces = options["traces"]
        # 多工况按行展开，避免条件数增加时把每幅图压成一条线。
        rows = len(traces) if is_trajectory and len(traces) > 1 else 2
        extra = self._result.extras
        if kind in (ALIGNMENT, UPDATES) or (kind == CONVERGENCE and len(fit_runs(self._result)) == 2):
            rows = 3
        self.canvas.setMinimumSize(850 if kind in (SPECTRUM, CONVERGENCE) else 660,
                                   max(485, 205 * rows + 65))
        if kind in PANEL_LABELS:
            self._status.setText(panel_status(self._result, kind))
        elif is_trajectory:
            label = "仿真位置真值已加载" if self._current.truth_nm is not None else "当前参考为名义步进"
            self._status.setText(f"{self._current.label} · {label} · 图中 {len(traces)} 轮")
        elif kind == SPECTRUM:
            source = "全帧功率谱重心" if extra["k0_source"] == "automatic" else "手动输入"
            self._status.setText(f"K₀ 取自{source} · 圆点为原始频谱点，插值仅用于显示 · {self.reference_select.currentText()}")
        elif kind == WAVEFORM:
            self._status.setText(f"初始与最终复谱直接合成公共波形 · {self.reference_select.currentText()} 残差取最长连续拟合段")
        elif kind == EXTENSION:
            prediction = extra.get("bridgev2_fit", {}).get("gapPrediction")
            if prediction:
                rule = f"首尾保留初始化间隔，内部暗区和交界处由 {prediction['model']} 预测。"
            elif extra.get("analysis_method") in INTERVAL_MODES:
                rule = "首尾、内部暗区和交界处沿用初始化间隔。"
            else:
                rule = "首尾沿用初始化间隔，内部暗区沿用原模型。"
            self._status.setText(f"步长实线为有效估计，虚线为预测。{rule}预测帧不参与求高或评分。")
        elif kind == VALIDATION:
            val = extra["bridgev2_validation"]
            if "rms" in val:
                self._status.setText(f"固定 K₀ · {val['trainCount']} 个训练块 · {len(val['coordinates'])} 个共同有效留出块。"
                                     "留出块仅拟合自身高度、背景和增益。")
            else:
                self._status.setText(val["reason"])
        else:
            fit = extra["bridgev2_fit"]
            self._status.setText(f"本轮使用 {len(fit['activeFrames'])} 帧联合拟合 · 各次拟合分别计数，运动权重更新处拆分总目标。")
        draw_bridge_figure(self._figure, kind, self._result, **options)
        self.toolbar.update()
        self.canvas.draw_idle()
