"""Metro 工作流的窗口说明，区分初始频谱与最终非均匀重建。"""
from app.reconstruction.metro_options import MetroOptions
from app.reconstruction.high2g_new_config import High2GNewConfig


def describe_metro_window(mode: str, step_um: float, frames: int, settings: MetroOptions) -> str:
    """日志使用本次快照的真实配置，不把完整扫描或局部窗口写成固定64点。"""
    if mode != 'gfda-metro':
        raise ValueError(f'未知 Metro 工作流：{mode}')
    length = High2GNewConfig().window_length(step_um, frames)
    return f'GFDA-Metro 保留完整{frames}帧；初始局部频谱{length}帧，最终非均匀频谱使用完整扫描。'
