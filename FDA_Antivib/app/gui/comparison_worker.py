"""对比数据读取与调平共用的后台执行器。"""
from collections.abc import Callable

from PySide6.QtCore import QObject, Signal, Slot

from app.core.height_comparison import ComparisonData


class ComparisonWorker(QObject):
    loaded = Signal(ComparisonData)
    failed = Signal(str)

    def __init__(self, operation: Callable[[], ComparisonData]) -> None:
        super().__init__()
        self._operation = operation

    @Slot()
    def run(self) -> None:
        try:
            data = self._operation()
        except (OSError, ValueError) as error:
            self.failed.emit(str(error))
        else:
            self.loaded.emit(data)
