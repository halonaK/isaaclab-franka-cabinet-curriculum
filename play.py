"""[공용] 학습된 정책 재생

    uv run --extra isaacsim python $C/play.py --stage c1            # c1 의 가장 최근 결과
    uv run --extra isaacsim python $C/play.py --stage c4 --checkpoint <경로>/model_149.pt
"""

import argparse

from isaaclab.app import add_launcher_args, launch_simulation

from common import STAGES

parser = argparse.ArgumentParser(description="캐비닛 정책 재생")
parser.add_argument("--stage", choices=list(STAGES), required=True)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--engine", choices=["physx", "newton"], default="physx", help="물리 엔진")
add_launcher_args(parser)
parser.set_defaults(visualizer=["kit"])
args_cli = parser.parse_args()

import torch

from isaaclab.utils import instantiate

from common import latest_checkpoint, load_stage_cfg, make_runner, resolve_physics, show_frames


def main():
    env_cfg = load_stage_cfg(args_cli.stage)()
    env_cfg.play_mode()  # 재생용 설정 (환경 수 줄이기, 관찰 노이즈 끄기)
    env_cfg.scene.num_envs = args_cli.num_envs
    show_frames(env_cfg)  # 손잡이 목표 + 손끝·손가락 좌표계 화살표
    env_cfg = resolve_physics(env_cfg, args_cli.engine)
    env_cfg.sim.device = args_cli.device or "cuda:0"

    ckpt = args_cli.checkpoint or latest_checkpoint(args_cli.stage)
    print(f"[INFO] 체크포인트: {ckpt}")

    with launch_simulation(env_cfg, args_cli):
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.core.cabinet.config.franka.agents.rsl_rl_ppo_cfg import CabinetPPORunnerCfg

        env = instantiate(env_cfg)
        agent_cfg = CabinetPPORunnerCfg()
        agent_cfg.device = str(env.device)

        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = make_runner(env, agent_cfg, log_dir=None)
        runner.load(ckpt, map_location=agent_cfg.device)
        policy = runner.get_inference_policy(device=env.unwrapped.device)

        obs = env.get_observations()
        while env.unwrapped.sim.is_running():
            with torch.inference_mode():
                obs, _, dones, _ = env.step(policy(obs))
                policy.reset(dones)
        env.close()


if __name__ == "__main__":
    main()
