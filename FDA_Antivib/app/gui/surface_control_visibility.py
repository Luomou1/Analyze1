"""按当前方法显示实际需要的参数，同时折叠对应标签所在的整行。"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.gui.surface_controls import SurfaceControls


def update_control_visibility(controls: SurfaceControls) -> None:
    """保留隐藏参数的输入值，重新选择相应方法时恢复。"""
    method = controls.remove.currentData()
    enabled = controls.filter_mode.currentText() != 'Off'
    frequency = controls.filter_type.currentText() not in ('Average', 'Median', '2 Sigma')
    automatic = controls.filter_type.currentText().endswith(' Auto')
    physical = method in ('Fixed Rad Sphere', 'Fixed Angle Cone', 'Variable Angle Cone')
    fill = controls.fill.isChecked()
    exe_fill = controls.fill_method.currentData() == 'MetroPro EXE'
    for widget, visible in (
        (controls.radius, method == 'Fixed Rad Sphere'),
        (controls.cone_angle, method in ('Fixed Angle Cone', 'Variable Angle Cone')),
        (controls.zernike, method == 'Zernike Fringe'),
        (controls.trim_mode, controls.trim.value() > 0),
        (controls.spike_height, controls.spikes.isChecked()),
        (controls.fill_method, fill),
        (controls.fill_mode, fill and not exe_fill),
        (controls.fill_max, fill and controls.fill_mode.currentData() == 0),
    ):
        controls._shape_form.setRowVisible(widget, visible)
    for widget, visible in (
        (controls.filter_type, enabled),
        (controls.window, enabled and not frequency),
        (controls.filter_trim, enabled),
        (controls.pixel_size, physical or (enabled and frequency)),
        (controls.cutoff_shape, enabled and controls.filter_type.currentText() in ('FFT Fixed', 'FFT Auto')),
        (controls.low_frequency, enabled and frequency and not automatic and controls.filter_mode.currentText() != 'Low Pass'),
        (controls.low_wavelength, enabled and frequency and not automatic and controls.filter_mode.currentText() != 'Low Pass'),
        (controls.high_frequency, enabled and frequency and not automatic and controls.filter_mode.currentText() != 'High Pass'),
        (controls.high_wavelength, enabled and frequency and not automatic and controls.filter_mode.currentText() != 'High Pass'),
        (controls.auto_notice, enabled and automatic),
    ):
        controls._filter_form.setRowVisible(widget, visible)
