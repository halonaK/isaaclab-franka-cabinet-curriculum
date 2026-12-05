"""[공용] 캐비닛 커리큘럼 실습 공용 도구 (단계 파일들이 함께 사용)

보상 항 이름은 Isaac Lab 공식 FrankaCabinetEnvCfg (Isaac-Open-Drawer-Franka) 기준입니다.
"""

import glob
import importlib
import os
import re

# ──────────────────────────────────────────────────────────────────────
# 보상 묶음
# ──────────────────────────────────────────────────────────────────────
REACH = ["approach_ee_handle", "align_ee_handle"]  # ① 다가가기
GRASP = ["approach_gripper_handle", "align_grasp_around_handle", "grasp_handle"]  # ② 잡기
OPEN = ["open_drawer_bonus", "multi_stage_open_drawer"]  # ③ 열기
SMOOTH = ["action_rate_l2", "joint_vel"]  # ④ 다듬기
# joint_pos_limits, joint_vel_limits 는 '안전 벌점' → 모든 단계에서 항상 켜 둔다.

OFF = 0.0
# 보상 매니저는 가중치 0 인 항을 계산하지 않는다.
# success_rate 로그는 open_drawer_bonus 가 남기므로, 이 항만은 아주 작은 값으로 남겨 둔다.
LOG_ONLY = 1e-6


def turn_off(rewards, names):
    """보상 항들을 끈다 (가중치 0)."""
    for name in names:
        getattr(rewards, name).weight = OFF
    if "open_drawer_bonus" in names:
        rewards.open_drawer_bonus.weight = LOG_ONLY


# ──────────────────────────────────────────────────────────────────────
# 커리큘럼 시간 단위
# ──────────────────────────────────────────────────────────────────────
STEPS_PER_ITER = 96  # PPO 설정의 num_steps_per_env (iteration 1번 = env.step 96번)


def it(n_iter):
    """'n 번째 iteration' 을 커리큘럼이 쓰는 env.step 횟수로 바꾼다."""
    return n_iter * STEPS_PER_ITER


# ──────────────────────────────────────────────────────────────────────
# 단계 목록
# ──────────────────────────────────────────────────────────────────────
STAGES = {
    "c0": ("c0_explore", "C0EnvCfg"),
    "c1": ("c1_reach", "C1EnvCfg"),
    "c2": ("c2_align", "C2EnvCfg"),
    "c3": ("c3_grasp", "C3EnvCfg"),
    "c4": ("c4_open", "C4EnvCfg"),
    "c5": ("c5_smooth", "C5EnvCfg"),
    "c6": ("c6_auto_curriculum", "C6EnvCfg"),
    "c7": ("c7_harder", "C7EnvCfg"),
}
PREV_STAGE = {"c2": "c1", "c3": "c2", "c4": "c3", "c5": "c4", "c7": "c5"}


def load_stage_cfg(stage):
    """단계 이름(c1 ...)으로 그 단계의 환경 설정 클래스를 불러온다. 필요한 파일만 import 한다."""
    module_name, class_name = STAGES[stage]
    return getattr(importlib.import_module(module_name), class_name)


# --engine 이름 → 공식 설정의 프리셋 이름
# (옵션 이름을 --physics 로 하면 안 된다: Isaac Lab 런처가 그 이름을 가로채서 물리 설정을 통째로 바꿔 버린다)
#   physx  : Isaac Sim 의 PhysX. 화면이 있든 없든 항상 이것을 쓴다.
#            ('physx' 프리셋을 그대로 고르면 화면 없이 학습할 때 ovphysx 패키지를 찾다가 실패한다)
#   newton : Newton (Isaac Lab 3.0 공식 기본값)
PHYSICS_PRESET = {"physx": "isaacsim_physx", "newton": "newton_mjwarp"}


def resolve_physics(env_cfg, physics):
    """설정 안의 물리 엔진 선택지(PresetCfg)를 하나로 정한다. 시뮬레이터를 띄우기 전에 호출."""
    from isaaclab_tasks.utils import resolve_presets

    env_cfg = resolve_presets(env_cfg, (PHYSICS_PRESET.get(physics, physics),))

    # 안전장치: 그래도 '자동 선택(PhysxAutoCfg)' 이 남아 있으면 Isaac Sim PhysX 로 고정한다
    from isaaclab.physics import PhysxAutoCfg

    if physics == "physx" and isinstance(env_cfg.sim.physics, PhysxAutoCfg):
        env_cfg.sim.physics = env_cfg.sim.physics.isaacsim_physx

    print(f"[INFO] 물리 엔진: {type(env_cfg.sim.physics).__name__}  dt={env_cfg.sim.dt:.4f}  decimation={env_cfg.decimation}")
    return env_cfg


def show_frames(env_cfg):
    """좌표계 화살표 켜기: 손잡이 목표(cabinet_frame, 공식 설정에서 이미 켜짐) + 손끝·손가락(ee_frame)."""
    env_cfg.scene.cabinet_frame.debug_vis = True
    env_cfg.scene.ee_frame.debug_vis = True


# ──────────────────────────────────────────────────────────────────────
# 학습 도구
# ──────────────────────────────────────────────────────────────────────
LOG_ROOT = os.path.join("logs", "rsl_rl", "cabinet_curriculum")


def make_runner(env, agent_cfg, log_dir=None):
    """RSL-RL OnPolicyRunner 생성 (Isaac Lab release/3.0.0 과 main 브랜치 모두 동작)."""
    from isaaclab.utils import to_dict

    try:
        from isaaclab_rl.rsl_rl import check_rsl_rl_version, handle_deprecated_rsl_rl_cfg

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    except ImportError:
        pass

    from rsl_rl.runners import OnPolicyRunner

    return OnPolicyRunner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)


def load_weights(runner, path, device):
    """이전 단계에서 배운 신경망(actor, critic)만 가져온다. optimizer 와 iteration 은 새로 시작."""
    try:
        runner.load(
            path,
            load_cfg={"actor": True, "critic": True, "optimizer": False, "iteration": False},
            map_location=device,
        )
    except TypeError:  # 예전 rsl_rl
        runner.load(path, load_optimizer=False)


def latest_checkpoint(stage):
    """그 단계의 가장 최근 학습 폴더에서 마지막 model_*.pt 를 찾는다."""
    pattern = re.compile(rf"^\d{{4}}-\d\d-\d\d_\d\d-\d\d-\d\d_{stage}(_from_\w+)?$")
    runs = sorted(d for d in glob.glob(os.path.join(LOG_ROOT, "*")) if pattern.match(os.path.basename(d)))
    if not runs:
        raise FileNotFoundError(f"'{stage}' 학습 결과가 없습니다. 먼저 train.py --stage {stage} 를 실행하세요.")
    models = glob.glob(os.path.join(runs[-1], "model_*.pt"))
    if not models:
        raise FileNotFoundError(f"{runs[-1]} 에 model_*.pt 가 없습니다.")
    return max(models, key=lambda p: int(re.findall(r"model_(\d+)\.pt", p)[0]))
