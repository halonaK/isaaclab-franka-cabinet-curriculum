from isaaclab.utils import configclass

from c2_align import C2EnvCfg


@configclass
class C3EnvCfg(C2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 잡기 묶음 세 항의 공식 가중치
        self.rewards.approach_gripper_handle.weight = 5.0
        self.rewards.align_grasp_around_handle.weight = 0.125
        self.rewards.grasp_handle.weight = 0.5
