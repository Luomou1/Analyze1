"""Metro 并列算法参数，运行中使用冻结快照。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from app.gui.high2g_controls import High2GNewControls
from app.core.result_model import AnalysisResult
from app.reconstruction.high2g_new_config import High2GNewConfig
from app.reconstruction.metro_options import MetroOptions


class MetroControls(QWidget):
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self._mode = 'gfda-metro'
        self._scan_window: ModelMotionWindow | None = None
        self._result: AnalysisResult | None = None
        self.modulation_form = QWidget(self)
        form = QFormLayout(self.modulation_form)
        self.modulation = QDoubleSpinBox(self)
        self.modulation.setRange(0, 100)
        self.modulation.setValue(7.)
        self.modulation.setSuffix(' %')
        self.modulation.setAccessibleName('Metro 最小调制度')
        self.modulation.valueChanged.connect(lambda _value: self.changed.emit())
        form.addRow('最小调制度', self.modulation)
        layout.addWidget(self.modulation_form)
        self.model_form = QWidget(self)
        model_layout = QVBoxLayout(self.model_form)
        self._frontend_dialog = QDialog(self)
        self._frontend_dialog.setWindowTitle('ModelFit 初始频谱设置')
        dialog_layout = QVBoxLayout(self._frontend_dialog)
        self.frontend = High2GNewControls(self._frontend_dialog, title='ModelFit 初始频谱')
        self.frontend.show()
        self.frontend.changed.connect(self.changed.emit)
        dialog_layout.addWidget(self.frontend)
        close = QDialogButtonBox(QDialogButtonBox.Close, self._frontend_dialog)
        close.rejected.connect(self._frontend_dialog.close)
        dialog_layout.addWidget(close)
        self.frontend_button = QPushButton('初始频谱与窗口设置…', self)
        self.frontend_button.clicked.connect(self._frontend_dialog.open)
        model_layout.addWidget(self.frontend_button)
        fields = QFormLayout()
        self.iterations = QSpinBox(self)
        self.iterations.setRange(1, 11); self.iterations.setValue(11)
        self.candidates = QSpinBox(self)
        self.candidates.setRange(8, 1000000); self.candidates.setValue(2000)
        self.adjust_amplitude = QCheckBox('幅值二倍频修正', self)
        fields.addRow('最多迭代次数', self.iterations)
        fields.addRow('代表像素目标', self.candidates)
        fields.addRow(self.adjust_amplitude)
        model_layout.addLayout(fields)
        layout.addWidget(self.model_form)
        for spin in (self.iterations, self.candidates):
            spin.valueChanged.connect(lambda _value: self.changed.emit())
        self.adjust_amplitude.toggled.connect(lambda _checked: self.changed.emit())
        self.scan_button = QPushButton('模型扫描轨迹诊断', self)
        self.scan_button.setEnabled(False)
        self.scan_button.clicked.connect(self._show_scan)
        layout.addWidget(self.scan_button)
        self.note = QLabel('GFDA-Metro：局部窗口自动公共K0，完整帧非均匀重建，保留恢复坐标。', self)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.set_mode('gfda-metro')
        self.hide()

    def options(self) -> MetroOptions:
        frontend = (self.frontend.config() if self._mode == 'modelfit' else
                    High2GNewConfig(modulation_percent=self.modulation.value()))
        return MetroOptions(frontend=frontend, model_iterations=self.iterations.value(),
            model_candidates=self.candidates.value(), model_adjust_amplitude=self.adjust_amplitude.isChecked())

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        model = mode == 'modelfit'
        self.model_form.setVisible(model)
        self.modulation_form.setVisible(not model)
        self.scan_button.setVisible(mode in {'modelfit', 'originmodelfit'})
        self.note.setText('ModelFit：保留本机模型链，自动公共K0；相位图为模型拟合相位。' if model else
            'originmodelfit：固定64帧提取，独立模型窗口和11轮上限；自动公共K0，绝对高度原点尚未认证。' if mode == 'originmodelfit' else
            'GFDA-Metro：局部窗口自动公共K0，完整帧非均匀重建，保留恢复坐标。')

    def set_result(self, result: AnalysisResult | None) -> None:
        self.close_diagnostics()
        self._result = result if result is not None and result.extras.get('model_applied') else None
        self.scan_button.setEnabled(self._result is not None)

    def _show_scan(self) -> None:
        if self._result is not None:
            from app.gui.model_diagnostics import ModelMotionWindow

            self.close_diagnostics()
            self._scan_window = ModelMotionWindow(self._result, self.window())
            self._scan_window.show()

    def close_diagnostics(self) -> None:
        self._frontend_dialog.close()
        if self._scan_window is not None:
            self._scan_window.close()
            self._scan_window.deleteLater()
            self._scan_window = None
