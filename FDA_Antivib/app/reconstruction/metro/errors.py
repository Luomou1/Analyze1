"""可向界面和命令行传递的明确错误。"""

from enum import StrEnum


class ErrorCode(StrEnum):
    INPUT = "input"
    CONFIG = "config"
    SIGNAL = "signal"
    MOTION = "motion"
    CANCELLED = "cancelled"
    OUTPUT = "output"


class MetroError(ValueError):
    """错误包含稳定类别，界面显示具体原因而不回退到其他算法。"""

    def __init__(self, code: ErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class Cancelled(MetroError):
    def __init__(self) -> None:
        super().__init__(ErrorCode.CANCELLED, "计算已取消。")
