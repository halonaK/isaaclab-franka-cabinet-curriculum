"""[공용] 단계별 학습 스크립트

사용법 (Isaac Lab 폴더에서)
    uv run --extra isaacsim python $C/train.py --stage c1
    uv run --extra isaacsim python $C/train.py --stage c2 --resume prev   # c1 에서 배운 것을 이어받아 시작
    uv run --extra isaacsim python $C/train.py --stage c4                 # 비교용: 처음부터

--resume prev  : 바로 앞 단계(c2←c1, c3←c2, c4←c3, c5←c4, c7←c5)의 마지막 체크포인트에서 시작
--resume <경로> : 특정 model_*.pt 에서 시작
"""

import argparse
import os
from datetime import datetime

from isaaclab.app import add_launcher_args, launch_simulation

from common import STAGES

parser = argparse.ArgumentParser(description="캐비닛 커리큘럼 학습")
parser.add_argument("--stage", choices=list(STAGES), required=True)
parser.add_argument("--resume", default=None, help="'prev' 또는 model_*.pt 경로")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--max_iterations", type=int, default=150)
parser.add_argument("--engine", choices=["physx", "newton"], default="physx", help="물리 엔진")
parser.add_argument("--seed", type=int, default=42)
add_launcher_args(parser)
args_cli = parser.parse_args()

from isaaclab.utils import instantiate

from common import LOG_ROOT, PREV_STAGE, latest_checkpoint, load_stage_cfg, load_weights, make_runner, resolve_physics


def main():
    env_cfg = load_stage_cfg(args_cli.stage)()
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.seed
    env_cfg = resolve_physics(env_cfg, args_cli.engine)
    env_cfg.sim.device = args_cli.device or "cuda:0"

    # 어디서부터 시작할지
    resume_path, run_name = None, args_cli.stage
    if args_cli.resume == "prev":
        prev = PREV_STAGE.get(args_cli.stage)
        if prev is None:
            raise ValueError(f"{args_cli.stage} 는 이어받을 앞 단계가 없습니다.")
        resume_path, run_name = latest_checkpoint(prev), f"{args_cli.stage}_from_{prev}"
    elif args_cli.resume:
        resume_path, run_name = args_cli.resume, f"{args_cli.stage}_from_ckpt"

    log_dir = os.path.abspath(os.path.join(LOG_ROOT, datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + run_name))
    print(f"[INFO] 단계: {args_cli.stage}   시작점: {resume_path or '처음부터'}")
    print(f"[INFO] 로그: {log_dir}")

    with launch_simulation(env_cfg, args_cli):
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from isaaclab_tasks.core.cabinet.config.franka.agents.rsl_rl_ppo_cfg import CabinetPPORunnerCfg

        env = instantiate(env_cfg)
        print(env.reward_manager)  # 이번 단계에서 켜진 보상 항 확인

        agent_cfg = CabinetPPORunnerCfg()
        agent_cfg.max_iterations = args_cli.max_iterations
        agent_cfg.seed = args_cli.seed
        agent_cfg.device = str(env.device)
        agent_cfg.experiment_name = "cabinet_curriculum"

        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = make_runner(env, agent_cfg, log_dir=log_dir)
        if resume_path:
            load_weights(runner, resume_path, agent_cfg.device)
        runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
        env.close()


if __name__ == "__main__":
    main()
