"""明确可复现的模型自由度，不用数据集名称选择不同算法。"""
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True,slots=True)
class Config:
    label: str
    response_degree: int=5
    phase_rank: int|None=None
    width_mode: Literal['joint','moment','fixed']='joint'
    fixed_width_um: float=.55
    search: Literal['all','top3','top1']='all'
    iterations: int=40

    def __post_init__(self) -> None:
        if self.response_degree not in (0,1,3,5):raise ValueError('响应阶数仅0/1/3/5')
        if self.phase_rank is not None and self.phase_rank<0:raise ValueError('共同相位秩须非负')
        if self.fixed_width_um<=0 or self.iterations<0:raise ValueError('宽度及预算非法')


VARIANTS=(Config('v01_equivalent'),Config('width_moment',width_mode='moment'),
    Config('width_fixed055',width_mode='fixed'),Config('response3',response_degree=3),
    Config('response1',response_degree=1),Config('response0',response_degree=0),
    Config('phase32',phase_rank=32),Config('phase16',phase_rank=16),Config('phase8',phase_rank=8),
    Config('phase0',phase_rank=0),Config('compact_r3_t16_w055',response_degree=3,phase_rank=16,width_mode='fixed'),
    Config('compact_r3_t8_w055',response_degree=3,phase_rank=8,width_mode='fixed'))
