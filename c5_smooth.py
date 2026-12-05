from isaaclab.utils import configclass

from c4_open import C4EnvCfg


@configclass
class C5EnvCfg(C4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 다듬기 묶음 두 항의 가중치 (벌점이므로 부호에 주의)
        self.rewards.action_rate_l2.weight = -0.05
        self.rewards.joint_vel.weight = -5.0
