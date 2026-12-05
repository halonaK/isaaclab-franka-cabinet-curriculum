import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from c1_reach import C1EnvCfg
from common import it


def switch_on(term_name, weight, at_iter):
    return CurrTerm(
        # 정해진 스텝이 지나면 보상 가중치를 바꾸는 Isaac Lab 커리큘럼 함수
        func=mdp.modify_reward_weight,
        # at_iter 번째 iteration 에 가중치를 켠다
        params={"term_name": term_name, "weight": weight, "num_steps": it(at_iter)},
    )


@configclass
class C6CurriculumCfg:
    align = switch_on("align_ee_handle", 0.5, at_iter=20)

    approach_gripper = switch_on("approach_gripper_handle", 5.0, at_iter=50)
    align_grasp = switch_on("align_grasp_around_handle", 0.125, at_iter=50)
    grasp = switch_on("grasp_handle", 0.5, at_iter=50)

    # 서랍 열기 보상
    open_bonus = switch_on("open_drawer_bonus", 7.5, at_iter=90)
    open_stages = switch_on("multi_stage_open_drawer", 1.0, at_iter=90)

    action_rate = switch_on("action_rate_l2", -0.05, at_iter=130)
    joint_vel = switch_on("joint_vel", -5.0, at_iter=130)


@configclass
class C6EnvCfg(C1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 위에서 만든 커리큘럼 적용
        self.curriculum = C6CurriculumCfg()
