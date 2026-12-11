"""研究计算边界的显式错误类型；调用方可区别数据/可辨识性和依赖未完成。"""


class LgError(ValueError):
    reason: str

    def __init__(self,reason: str) -> None:
        self.reason=reason
        super().__init__(reason)
