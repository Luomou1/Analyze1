"""在加载 Qt/VTK 前设置本程序的 Windows 显卡偏好。"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

GPU_PREFERENCES_KEY: Final = r"Software\Microsoft\DirectX\UserGpuPreferences"
RELAUNCH_MARKER: Final = "--gpu-preference-ready"


@dataclass(frozen=True, slots=True)
class GpuPreferenceResult:
    changed: bool = False
    error: str = ""


def high_performance_value(existing: str) -> str:
    """自动模式改为高性能，保留用户明确的节能/高性能选择及其他标志。"""
    fields = [part for part in existing.split(";") if part]
    choices = [part for part in fields if part.startswith("GpuPreference=")]
    if choices and choices != ["GpuPreference=0"]:
        return existing
    if choices:
        fields[fields.index("GpuPreference=0")] = "GpuPreference=2"
    else:
        fields.append("GpuPreference=2")
    return ";".join(fields) + ";"


def configure_packaged_gpu() -> GpuPreferenceResult:
    """仅登记当前打包 EXE；源码运行不修改 Python 或全局显卡设置。"""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return GpuPreferenceResult()
    import winreg

    executable = str(Path(sys.executable).resolve())
    try:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, GPU_PREFERENCES_KEY,
                                access=winreg.KEY_READ | winreg.KEY_WRITE) as key:
            try:
                value, value_type = winreg.QueryValueEx(key, executable)
            except FileNotFoundError:
                value, value_type = "", winreg.REG_SZ
            if value_type != winreg.REG_SZ:
                return GpuPreferenceResult(error="本程序的显卡偏好不是字符串，未覆盖现有设置。")
            updated = high_performance_value(value)
            if updated == value:
                return GpuPreferenceResult()
            winreg.SetValueEx(key, executable, 0, winreg.REG_SZ, updated)
    except OSError as error:
        return GpuPreferenceResult(error=f"无法登记本程序的显卡偏好：{error}")
    return GpuPreferenceResult(changed=True)


def relaunch_for_gpu_preference(args: list[str]) -> None:
    """Windows 在进程启动时选择显卡，首次登记后只重启一次。"""
    environment = os.environ.copy()
    # PyInstaller onefile 子进程必须重新初始化自己的解包环境。
    environment["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    subprocess.Popen([sys.executable, *args, RELAUNCH_MARKER], env=environment,
                     creationflags=subprocess.CREATE_NO_WINDOW)
