"""迁入数值模块共用类型，不依赖原 Metro 应用的结果和界面模型。"""
from collections.abc import Callable
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
DiagnosticValue: TypeAlias = FloatArray | float | int | str
Progress: TypeAlias = Callable[[int, str], None]
