from isaaclab.utils import configclass

from isaaclab_tasks.core.cabinet.config.franka.joint_pos_env_cfg import FrankaCabinetEnvCfg

from common import GRASP, OPEN, REACH, SMOOTH, turn_off


@configclass
class C1EnvCfg(FrankaCabinetEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 모든 보상 묶음을 끈 뒤 '다가가기' 항 하나만 공식 가중치로 다시 켠다
        turn_off(self.rewards, REACH + GRASP + OPEN + SMOOTH)
        self.rewards.approach_ee_handle.weight = 2.0
