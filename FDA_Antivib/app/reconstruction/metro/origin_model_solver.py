"""Analysis.Core EquationSolver：绝对主元门限、部分选主元及失败清零。"""

from typing import Final

import numpy as np
from numpy.typing import NDArray

from app.reconstruction.metro.types import FloatArray

PIVOT_TOLERANCE: Final = 1e-10


def solve_equations(matrix: FloatArray, rhs: FloatArray) -> tuple[FloatArray, NDArray[np.bool_]]:
    """18E960/18FBC0：失败返回false且输出全零；不以NumPy的奇异判定替代。"""
    count, width, _ = matrix.shape
    augmented = np.concatenate((matrix.copy(), rhs[..., None]), axis=2)
    solved = np.ones(count, dtype=bool)
    result = np.zeros((count, width))
    for column in range(width):
        rows = np.flatnonzero(solved)
        if not len(rows):
            break
        pivot = np.full(len(rows), column)
        magnitude = np.abs(augmented[rows, column, column])
        # 原厂严格更大才更换主元，并列保留较早行；NaN比较不更新。
        for candidate in range(column+1, width):
            larger = np.abs(augmented[rows, candidate, column]) > magnitude
            pivot[larger] = candidate
            magnitude[larger] = np.abs(augmented[rows[larger], candidate, column])
        saved = augmented[rows, column].copy()
        augmented[rows, column] = augmented[rows, pivot]
        augmented[rows, pivot] = saved
        singular = np.abs(augmented[rows, column, column]) < PIVOT_TOLERANCE
        solved[rows[singular]] = False
        rows = rows[~singular]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for target in range(column+1, width):
                factor = -augmented[rows, target, column]/augmented[rows, column, column]
                augmented[rows, target, column] = 0.
                augmented[rows, target, column+1:] += factor[:, None]*augmented[rows, column, column+1:]
    rows = np.flatnonzero(solved)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for column in range(width-1, -1, -1):
            value = augmented[rows, column, width].copy()
            for following in range(width-1, column, -1):
                value -= augmented[rows, column, following]*result[rows, following]
            result[rows, column] = value/augmented[rows, column, column]
    return result, solved


def native_clamp(values: FloatArray, lower: float, upper: float) -> FloatArray:
    """48030/48B50的显式比较：NaN落到下限，不同于np.clip(NaN)。"""
    return np.where(values >= lower, np.where(values > upper, upper, values), lower)
