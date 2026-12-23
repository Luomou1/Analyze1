"""仅在首次创建二维图时导入 Matplotlib 工具栏。"""
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT


class PlotToolbar(NavigationToolbar2QT):
    """为绘图工具栏补充统一 Home 行为。"""

    def home(self, *args) -> None:
        """优先调用画布自定义复位逻辑，缺失时退回默认 Home。"""
        if hasattr(self.canvas, "reset_view"):
            self.canvas.reset_view()
        else:
            super().home(*args)
