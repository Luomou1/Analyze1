"""主程序中并列的固定 Antivib 身份。"""
ANTIVIB_MODES = {
    'antivib': 'Antivib',
    'antivib_as': 'Antivib-AS',
    'antivib_v02': 'Antivib v0.2',
    'antivib_as_v02': 'Antivib-AS v0.2',
    'antivib_v03': 'Antivib v0.3',
}
DEFAULT_SPATIAL_STRIDE = 32
# 冻结实现含多份 P×T 中间量；上限用于拒绝超预算输入，禁止静默抽样。
MAX_OBSERVATIONS = 4_000_000
