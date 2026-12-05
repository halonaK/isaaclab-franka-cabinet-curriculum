from isaaclab.utils import configclass

from c3_grasp import C3EnvCfg


# 앞 단계 설정을 물려받아 새 보상 항만 켠다
@configclass
class C4EnvCfg(C3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 열기 묶음 두 항의 공식 가중치
        self.rewards.open_drawer_bonus.weight = 7.5
        self.rewards.multi_stage_open_drawer.weight = 1.0
