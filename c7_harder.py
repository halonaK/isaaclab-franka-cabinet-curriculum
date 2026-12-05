import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from c5_smooth import C5EnvCfg
from common import it


def change_after(env, env_ids, old_value, value, num_steps):
    if env.common_step_counter > num_steps:
        return value
    # '바꾸지 않음' 을 뜻하는 특수 값
    return mdp.modify_term_cfg.NO_CHANGE


@configclass
class C7CurriculumCfg:
    wider_reset = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            # 리셋할 때 로봇 관절을 흐트러뜨리는 이벤트 항 이름
            "address": "events.reset_robot_joints.params.position_range",
            "modify_fn": change_after,
            # 넓힐 범위 (기존 ±0.1 rad → ±0.2 rad)
            "modify_params": {"value": (-0.2, 0.2), "num_steps": it(50)},
        },
    )


@configclass
class C7EnvCfg(C5EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.curriculum = C7CurriculumCfg()
