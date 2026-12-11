"""嵌入 Qt 标签页的 Matplotlib 画布。"""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg


class TabFigureCanvas(FigureCanvasQTAgg):
    def draw_idle(self) -> None:
        # QtAgg 的 paintEvent 会消费待绘标志。隐藏的标签页在显示时才有实际尺寸，
        # 由控件请求重绘也能让 Qt 在窗口关闭时一并撤销未处理的事件。
        if not getattr(self, "_is_drawing", False):
            self._draw_pending = True
            self.update()
