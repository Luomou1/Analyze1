"""重心版的条纹级次、原帧号和 Origin 数据一致性。"""

import numpy as np
import pytest


def test_full_step_view_and_origin_keep_predictions_out_of_observations():
    from types import SimpleNamespace
    from matplotlib.figure import Figure
    from app.plotting.bridge_diagnostics import Trajectory, TRAJECTORY, EXTENSION, ORDER, draw_bridge_figure
    from app.plotting.bridge_panels import panel_profiles
    from app.plotting.bridge_profiles import extension_profiles
    from app.plotting.origin_data import trajectory_profiles
    from app.plotting.origin_project import _legend_name

    z = np.cumsum([0, 49, 52, 48, 46, 53, 50, 51, 49, 48, 54, 47])
    valid = np.isin(np.arange(z.size), [2, 3, 4, 7, 8, 9])
    measured = np.where(valid, z, np.nan)
    steps = np.diff(measured)
    nominal = np.arange(len(z))*50
    data = dict(scan_positions_used_um=measured/1000, scan_positions_raw_um=nominal/1000,
                scan_position_correction_um=(measured-nominal)/1000, nominal_step_um=.05,
                scan_step_used_um=steps/1000, bridgev2_model_positions_um=z/1000,
                bridgev2_support=valid, bridgev2_fit={})
    result = SimpleNamespace(extras=data)
    trace = Trajectory.from_result(result, "测试轮次")
    for kind, panel, offset in (
        (EXTENSION, list(extension_profiles(result))[1], 0),
        (ORDER, panel_profiles(result, ORDER)[1], 0),
        (TRAJECTORY, trajectory_profiles([trace])[1], 50),
    ):
        actual, predicted = panel.curves
        np.testing.assert_allclose(steps-offset, actual.y)
        assert "Predicted" == _legend_name(predicted.name)
        assert len(steps) == len(actual.x)
        for i in np.flatnonzero(~np.isfinite(steps)):
            np.testing.assert_allclose([z[i+1]-z[i]-offset], predicted.y[predicted.x == i+2])
        fig = Figure()
        draw_bridge_figure(fig, kind, result)
        lines = [l for l in fig.axes[-1].lines if not l.get_label().startswith("_")]
        assert ["-", "--"] == [l.get_linestyle() for l in lines]
        assert [2., 2.] == [l.get_linewidth() for l in lines]
        np.testing.assert_allclose(predicted.y, lines[-1].get_ydata())
    assert len(trajectory_profiles([trace.with_truth(nominal)])[1].curves) == 1
    np.testing.assert_equal(steps/1000, data["scan_step_used_um"])


def test_order_check_keeps_gaps_and_reverse_motion():
    from app.reconstruction.bridge_centroid.joint import _order_shift

    # 两段之间的空白不提供步长约束。小幅反向运动不需要改变级次。
    frames = np.array([2, 3, 4, 5, 6, 12, 13, 14, 15, 16])
    z = np.array([.1, .15, .2, .25, .55, .8, .85, .83, .9, .95])
    shift = _order_shift(z, frames, .29)
    np.testing.assert_allclose([0, 0, 0, 0, -.29, 0, 0, 0, 0, 0], shift)
    np.testing.assert_allclose(-shift, _order_shift(-z, frames, .29))
    np.testing.assert_allclose(shift, _order_shift(z + 50., frames, .29))


@pytest.mark.parametrize("loss,cost,converged,chosen", [
    (19., 23., True, True), (21., 22., True, False),
    (19., 25., True, False), (18., 21., False, False),
])
def test_second_fit_compares_like_for_like(monkeypatch, loss, cost, converged, chosen):
    from app.reconstruction.bridge_centroid import joint
    from types import SimpleNamespace

    first = np.array([0., .05, .1, .15, -.08])
    motion = (np.eye(5), .01, 4)
    calls = []

    def solve(ref, z, height, q, spectrum, gauge, dynamic, osc, frames, basis, constraint,
              fixed_motion=None):
        calls.append(fixed_motion)
        retry = len(calls) > 1
        if retry:
            assert fixed_motion is motion
            assert z[-1] == pytest.approx(.21)
        trace = dict(parameterUpdates=np.array([[.01, .2, .3]]), dataLoss=np.array([loss if retry else 20.]),
                     objective=np.array([cost if retry else 24.]), converged=converged if retry else True)
        return z, height, spectrum, trace, np.eye(5), motion

    monkeypatch.setattr(joint, "_fit_once", solve)
    gauge = SimpleNamespace(center=2*np.pi/.29)
    result = joint.joint_fit(None, first, None, None, None, gauge, True, [], np.arange(5))
    assert len(calls) == 2
    assert result[0][-1] == pytest.approx(.21 if chosen else -.08)
    assert result[3]["orderCheck"]["accepted"] is chosen
    np.testing.assert_array_equal(1000*first, result[3]["orderCheck"]["firstPositionNm"])
    assert result[3]["orderCheck"]["firstUpdates"].shape == (1, 3)
    assert result[3]["orderCheck"]["otherFit"]["objective"][-1] == (24. if chosen else cost)
    assert "orderCheck" not in result[3]["orderCheck"]["otherFit"]


def test_extension_uses_initial_intervals_and_keeps_the_internal_gap():
    from app.reconstruction.bridge_centroid import extend_ends
    initial = np.array([0., 48, 100, 151, 200, 250, 302, 350, 397, 450])
    z = np.array([0., 48, 110, 161, 209, 258, 314, 368, 397, 450])
    valid = np.array([0, 0, 1, 1, 1, 1, 1, 1, 0, 0], dtype=bool)
    np.testing.assert_equal([10, 58, 110, 161, 209, 258, 314, 368, 415, 468],
                            extend_ends(initial, z, valid))
    valid[4] = False
    assert extend_ends(initial, z, valid)[4] == 209
    np.testing.assert_equal([0, 48, 110, 161, 209, 258, 314, 368, 397, 450], z)
    np.testing.assert_equal(z, extend_ends(initial, z, np.ones_like(valid)))


def test_residual_spectrum_uses_original_frame_spacing_without_padding_gaps():
    from app.plotting.bridge_profiles import residual_spectrum
    residual = 3.5*np.cos(2*np.pi*np.arange(120)/6) + 17
    freq, amp = residual_spectrum(residual)
    assert freq[amp.argmax()] == pytest.approx(1/6)
    assert amp.max() == pytest.approx(3.5)
    residual[30:60] = np.nan
    freq, amp = residual_spectrum(residual)
    assert len(freq) == 31
    assert amp.max() == pytest.approx(3.5)


def test_three_validation_fits_use_disjoint_reference_areas():
    from app.reconstruction.bridge_centroid.validation import reference_split
    coords = (np.indices((24, 24)).reshape(2, -1).T * 12)
    train, held = reference_split(coords)
    assert len(held) > 50 and len(train) > len(held)
    dist = abs(coords[train, None, :] - coords[held]).max(axis=2)
    assert np.min(dist) > 4
    a, b = reference_split(coords)
    np.testing.assert_array_equal(a, train)
    np.testing.assert_array_equal(b, held)


def test_held_out_signals_do_not_set_shared_step_or_spectrum():
    from app.reconstruction.bridge_centroid.validation import compare_references, reference_split
    from app.reconstruction.bridge_centroid.model import References
    from threadpoolctl import threadpool_limits

    coords = np.indices((8, 8)).reshape(2, -1).T * 12
    _, held = reference_split(coords)
    t = np.arange(101)
    u = t[None, :]*.05 - np.linspace(1.8, 3.2, len(coords))[:, None]
    raw = 2050 + 900*np.exp(-.5*(u/.43)**2)*np.cos(4*np.pi*u/.57)
    raw += np.random.default_rng(5).normal(0, 6, raw.shape)
    active = (t >= 12) & (t <= 88)
    def evaluate(x):
        ref = References(x, np.full(len(x), 36.), coords)
        return compare_references(ref, active, .05, 2*np.pi/.57, False)
    with threadpool_limits(2, user_api="blas"):
        a = evaluate(raw)
        altered = raw.copy()
        altered[held] += 20*np.cos(t)
        b = evaluate(altered)
    assert a["rms"].shape == (3, len(held))
    assert a["slopesNm"][0] == pytest.approx(50.)
    np.testing.assert_equal(a["slopesNm"], b["slopesNm"])
    np.testing.assert_equal(coords[held]+1, a["coordinates"])
    assert np.all(np.median(b["rms"], axis=1) > np.median(a["rms"], axis=1))
    assert active[a["frames"]-1].all()


def test_effective_frame_log_describes_original_numbers():
    from app.gui.worker import _frame_summary

    assert _frame_summary(np.array([0, 1, 1, 0, 1, 0, 1, 1])) == "有效帧 5/8，原始帧号 2–3、5、7–8"
    assert _frame_summary([0, 0]) == "有效帧 0/2"
    assert _frame_summary([True]) == "有效帧 1/1，原始帧号 1"


def test_failed_origin_export_leaves_existing_project_intact(tmp_path, monkeypatch):
    from app.plotting import origin_project

    target = tmp_path / "扫描路线.opju"
    target.write_bytes(b"old")

    def fail(staged, profiles, progress):
        staged.write_bytes(b"incomplete")
        raise OSError("Origin could not save")

    monkeypatch.setattr(origin_project, "_write", fail)
    with pytest.raises(OSError, match="could not save"):
        origin_project.save_origin_project(target, [object()])
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


def test_origin_english_legend_includes_segment_and_truth_modes():
    from app.plotting.origin_project import _legend_name

    assert _legend_name("总目标第2段") == "Total cost 2"
    assert _legend_name("仿真真值") == "Ground truth"
    assert _legend_name("相对仿真真值") == "Step error"


def test_origin_uses_native_line_template_and_actual_curve_count():
    from types import SimpleNamespace
    from unittest.mock import Mock, call
    from app.plotting.origin_project import _plot
    from app.plotting.origin_data import Curve, Profile

    # 仅加粗图中每一条数据线，配色、线型和坐标轴仍由模板控制。
    x = np.arange(3.)
    profile = Profile("扫描路线对比", "原始帧号", "累计位置",
                      (Curve("名义扫描路线", x, x), Curve("估计扫描路线", x, x + .1)), yunit="nm")
    sheet, op, layer = Mock(), Mock(), Mock()
    tags = {key: SimpleNamespace(text="", show=True) for key in ("XB", "YL", "Legend")}
    layer.label.side_effect = tags.get
    layer.xlim = layer.ylim = (0., 2., 1.)
    op.lt_float.return_value = .4
    layer.plot_list.return_value = [object(), object()]
    op.find_graph.return_value = [layer]
    _plot(profile, sheet, op)
    sheet.activate.assert_called_once()
    assert sheet.from_list.call_count == 3
    assert "worksheet -s 1 0 3 0" in op.lt_exec.call_args.args[0]
    assert "worksheet -p 200 Y轴折线;" in op.lt_exec.call_args.args[0]
    assert tags["XB"].text == "Frame number" and tags["YL"].text == "Scan position (nm)"
    assert tags["Legend"].text.splitlines() == [r"\l(1) Nominal", r"\l(2) Estimated"]
    assert [call.args[2] for call in sheet.from_list.call_args_list] == ["原始帧号", "名义扫描路线", "估计扫描路线"]
    assert all(call.args[4] == "扫描路线对比" for call in sheet.from_list.call_args_list)
    assert layer.set_float.call_args_list == [call("plot1.line.width", 2.0), call("plot2.line.width", 2.0)]
    for method in (layer.add_plot, layer.set_int, layer.set_xlim, layer.set_ylim):
        method.assert_not_called()


def test_log_convergence_preserves_template_minor_ticks():
    from unittest.mock import Mock
    from app.plotting.origin_project import _plot
    from app.plotting.origin_data import Curve, Profile

    layer, op = Mock(), Mock()
    layer.plot_list.return_value = [object()]
    layer.get_int.return_value = 1
    op.find_graph.return_value = [layer]
    curve = Curve("首次拟合", np.array([1., 2.]), np.array([.12, 1.e-6]))
    profile = Profile("复频谱相对变化量", "已接受更新次数", "复频谱相对变化量", (curve,), log_y=True)
    _plot(profile, Mock(), op)
    assert layer.axis("y").scale == "log10"
    layer.set_int.assert_called_once_with("y.minorticks", 1)
