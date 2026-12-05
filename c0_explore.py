"""C0. 둘러보기 — 공식 태스크(Isaac-Open-Drawer-Franka)를 그대로 열어 본다

실행하면 관찰·행동·보상·종료 매니저 표가 출력되고, 로봇이 무작위로 움직입니다.
  uv run --extra isaacsim python $C/c0_explore.py
공식 설정 그대로 학습해 보기 (기준점):
  uv run --extra isaacsim python $C/train.py --stage c0

확인할 것
  1) 관찰(policy) 항목과 전체 차원은?
  2) 행동은 무엇 무엇으로 이루어져 있나? (팔 관절, 그리퍼)
  3) 보상 항은 몇 개이고, 가중치가 가장 큰 항은?
  4) 종료 항은 무엇뿐인가? CartPole 과 무엇이 다른가?
"""

from isaaclab.utils import configclass

from isaaclab_tasks.core.cabinet.config.franka.joint_pos_env_cfg import FrankaCabinetEnvCfg


@configclass
class C0EnvCfg(FrankaCabinetEnvCfg):
    """공식 설정 그대로."""


def main():
    import argparse

    from isaaclab.app import add_launcher_args, launch_simulation

    parser = argparse.ArgumentParser(description="C0: 캐비닛 둘러보기")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--engine", choices=["physx", "newton"], default="physx", help="물리 엔진")
    add_launcher_args(parser)
    parser.set_defaults(visualizer=["kit"])
    args_cli = parser.parse_args()

    import torch

    from isaaclab.utils import instantiate

    from common import resolve_physics, show_frames

    env_cfg = C0EnvCfg()
    env_cfg.scene.num_envs = args_cli.num_envs
    show_frames(env_cfg)  # 손잡이 목표 + 손끝·손가락 좌표계 화살표
    env_cfg = resolve_physics(env_cfg, args_cli.engine)
    env_cfg.sim.device = args_cli.device or "cuda:0"

    with launch_simulation(env_cfg, args_cli):
        env = instantiate(env_cfg)
        print(env.observation_manager)
        print(env.action_manager)
        print(env.reward_manager)
        print(env.termination_manager)
        print(f"[INFO] 에피소드 길이: {env.max_episode_length} 스텝 ({env_cfg.episode_length_s} 초)")

        env.reset()
        while env.sim.is_running():
            with torch.inference_mode():
                action = 0.5 * torch.randn_like(env.action_manager.action)
                env.step(action)
        env.close()


if __name__ == "__main__":
    main()
