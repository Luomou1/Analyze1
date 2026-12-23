"""在单独的 COM 线程中导出 Origin 工程，界面线程只负责进度提示。"""
from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import QProgressDialog


class OriginExport(QThread):
    plotted = Signal(int)

    def __init__(self, path, profiles, parent):
        super().__init__(parent)
        self.path = path
        self.profiles = profiles
        self.error = ""
        self.progress = QProgressDialog("正在生成 Origin 工作表和曲线…", "", 0, len(profiles)+1, parent)
        self.progress.setWindowTitle("导出 Origin 工程")
        self.progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.progress.setCancelButton(None)
        self.progress.setMinimumDuration(0)
        self.progress.setValue(0)
        self.plotted.connect(self.progress.setValue)

    def run(self):
        import ctypes

        if not hasattr(ctypes, "windll"):
            self.error = "请在安装了 Origin 的 Windows 电脑上导出工程。"
            return
        status = ctypes.windll.ole32.CoInitialize(None)
        if status < 0:
            self.error = "无法初始化 Origin 的 COM 工作线程。"
            return
        try:
            from app.plotting.origin_project import save_origin_project
            save_origin_project(self.path, self.profiles, self.plotted.emit)
        except Exception as exc:
            self.error = f"请检查 Origin 是否可用及文件是否被占用。{exc}"
        finally:
            ctypes.windll.ole32.CoUninitialize()
