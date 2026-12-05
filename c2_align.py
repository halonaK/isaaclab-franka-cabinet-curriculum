from isaaclab.utils import configclass

from c1_reach import C1EnvCfg


# 앞 단계 설정을 물려받아 새 보상 항만 켠다
@configclass
class C2EnvCfg(C1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 방향 맞추기 항의 공식 가중치
        self.rewards.align_ee_handle.weight = 0.5
