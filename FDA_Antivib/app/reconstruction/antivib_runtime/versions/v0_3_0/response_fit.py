"""单扫描独立时域重建，交叉拟合不含高度平移的共享光程响应。"""

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from app.reconstruction.antivib_runtime.versions.v0_3_0.response_learning import learn
from app.reconstruction.antivib_runtime.timedomain import initial_heights
from app.reconstruction.antivib_runtime.versions.v0_2_0.noise import NoiseLaw
from app.reconstruction.antivib_runtime.versions.v0_2_0.pixel import profile, refine

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]
DISTANCE_LIMIT_UM: Final = 4.
RESPONSE_LIMIT: Final = .15
KNOT_STEP_UM: Final = .05
CURVATURE_RIDGE: Final = .2
UPDATES: Final = 3
HEIGHT_ITERATIONS: Final = 5


@dataclass(frozen=True, slots=True)
class Fit:
    height: Array
    wave: CubicSpline
    prediction: Array


def constrain(base: CubicSpline, proposal: CubicSpline) -> tuple[CubicSpline, float]:
    """禁止全局增益和沿光程平移的一阶分量，保持修正的紧支撑。"""
    x = base.x
    support = np.abs(x) < DISTANCE_LIMIT_UM
    v = np.c_[base(x), base(x, 1)]
    v /= np.linalg.norm(v, axis=0)
    taper = np.maximum(1. - (x/DISTANCE_LIMIT_UM)**2, 0.)**3
    gauge = v*taper[:, None]
    delta = np.where(support, proposal(x)-base(x), 0.)
    delta -= gauge @ np.linalg.solve(v.T @ gauge, v.T @ delta)
    peak = float(np.abs(delta).max())
    delta *= RESPONSE_LIMIT/max(RESPONSE_LIMIT, peak)
    return CubicSpline(x, base(x)+delta, extrapolate=False), min(RESPONSE_LIMIT, peak)


def fit(raw: Array, z: Array, base: CubicSpline, law: NoiseLaw, background: Array,
        training: Mask, active: Mask, *, seed: Array | None, constrained: bool) -> Fit:
    """拟合与预测像素互斥。留出模式的每一步只用原活动帧。"""
    learn_raw = raw[training][:, active]
    learn_z = z[active]
    learn_bg = background[active]
    learn_signal = learn_raw-learn_bg
    evaluate = ~training
    signal = raw[evaluate]-background
    h = (initial_heights(learn_signal, learn_z, base) if seed is None else seed[training])
    start = (initial_heights(signal[:, active], learn_z, base) if seed is None else seed[evaluate])
    use = np.ones(len(h), dtype=bool)
    wave = base
    for _ in range(UPDATES):
        proposed, _ = learn(learn_raw, learn_z, h, wave, law, learn_bg, use, KNOT_STEP_UM, CURVATURE_RIDGE)
        wave = constrain(base, proposed)[0] if constrained else proposed
        h = refine(learn_signal, learn_z, h, wave, law, learn_bg, iterations=HEIGHT_ITERATIONS)
    height = refine(signal, z, start, wave, law, background, active, iterations=HEIGHT_ITERATIONS)
    pred = profile(signal, z, height, wave, law, background, active).prediction+background
    return Fit(height, wave, pred[:, ~active])
