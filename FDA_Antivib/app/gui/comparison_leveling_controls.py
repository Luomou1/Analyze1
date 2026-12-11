"""对比分析只开放平面和三区两种调平方法。"""
from PySide6.QtWidgets import QComboBox, QFormLayout, QGroupBox, QLabel, QPushButton

from app.core.comparison_leveling import LevelingMethod


class ComparisonLevelingControls(QGroupBox):
    def __init__(self) -> None:
        super().__init__('调平')
        self.setObjectName('SurfaceControlGroup')
        form = QFormLayout(self)
        self.method = QComboBox()
        self.method.addItems([method.value for method in LevelingMethod])
        self.method.setAccessibleName('对比调平方法')
        form.addRow('调平方法', self.method)
        self.apply_button = QPushButton('应用调平')
        self.apply_button.setAccessibleName('对两组数据应用所选调平方法')
        form.addRow(self.apply_button)
        self.restore_button = QPushButton('恢复导入原值')
        form.addRow(self.restore_button)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        form.addRow(self.hint)
        self.result_label = QLabel('当前：导入原值（未调平）')
        self.result_label.setWordWrap(True)
        form.addRow(self.result_label)
        self.method.currentIndexChanged.connect(self._update_hint)
        self._update_hint()
        self.setEnabled(False)

    def selected_method(self) -> LevelingMethod:
        return LevelingMethod(self.method.currentText())

    def _update_hint(self) -> None:
        three_regions = self.selected_method() is LevelingMethod.THREE_REGIONS
        self.apply_button.setText('框选三区并调平' if three_regions else '应用调平')
        self.hint.setText(
            '分别为数据 A、B 框选三个区域：参考区 A、B 须同层，C 为测量区。'
            if three_regions else '分别以两组数据的全部有效点拟合平面并扣除。'
        )
