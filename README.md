# Isaac Lab Franka Cabinet — Reward Shaping Curriculum

Isaac Lab 공식 태스크 **Isaac-Open-Drawer-Franka**(Franka 로봇 서랍 열기)를 보상 항 단위로 쪼개어, 보상을 하나씩 켜 가며 PPO로 학습하는 단계별 강화학습 실습 코드입니다.

공식 설정은 보상 항 11개를 한 번에 켜고 학습합니다. 이 커리큘럼은 **다가가기 → 방향 맞추기 → 잡기 → 열기 → 다듬기** 순서로 보상을 늘려 가면서, 각 보상 항이 로봇 행동에 어떤 영향을 주는지 단계마다 영상과 TensorBoard로 확인하도록 구성했습니다.

## 단계 구성

| 단계 | 파일 | 켜는 보상 항 (가중치) | 내용 |
|---|---|---|---|
| C0 | c0_explore.py | 공식 설정 그대로 | 관찰·행동·보상·종료 매니저 확인, 기준 학습 |
| C1 | c1_reach.py | approach_ee_handle (2.0) | 손끝을 손잡이로 다가가기 |
| C2 | c2_align.py | + align_ee_handle (0.5) | 손 방향 맞추기 |
| C3 | c3_grasp.py | + approach_gripper_handle (5.0), align_grasp_around_handle (0.125), grasp_handle (0.5) | 손잡이 잡기 |
| C4 | c4_open.py | + open_drawer_bonus (7.5), multi_stage_open_drawer (1.0) | 서랍 열기 |
| C5 | c5_smooth.py | + action_rate_l2 (-0.05), joint_vel (-5.0) | 동작 다듬기 (벌점) |
| C6 | c6_auto_curriculum.py | C1~C5를 iteration 20/50/90/130에 자동으로 켬 | `modify_reward_weight` 자동 커리큘럼 |
| C7 | c7_harder.py | C5 + 리셋 관절 범위 ±0.1 → ±0.2 rad | `modify_term_cfg`로 난이도 올리기 |

`joint_pos_limits`, `joint_vel_limits`는 안전 벌점이므로 모든 단계에서 켜 둡니다. 각 단계는 앞 단계 설정 클래스를 상속해 새 보상 항만 추가합니다.

## 파일

| 파일 | 역할 |
|---|---|
| common.py | 보상 묶음 정의, 단계 목록, 물리 엔진 선택, 체크포인트 탐색 등 공용 도구 |
| train.py | 단계별 학습 (`--resume prev`로 앞 단계 정책을 이어받아 학습) |
| play.py | 학습된 정책 재생 (손잡이·손끝 좌표계 표시) |
| c0 ~ c7 | 단계별 환경 설정 |

## 실행

Isaac Lab 3.0 (`isaaclab_tasks.core.cabinet`) 기준입니다. Isaac Lab 폴더에서 실행하며, `$C`는 이 저장소 경로입니다.

```bash
export C=~/isaaclab-franka-cabinet-curriculum

# 둘러보기
uv run --extra isaacsim python $C/c0_explore.py

# 단계별 학습 (앞 단계 정책 이어받기)
uv run --extra isaacsim python $C/train.py --stage c1
uv run --extra isaacsim python $C/train.py --stage c2 --resume prev
uv run --extra isaacsim python $C/train.py --stage c3 --resume prev
uv run --extra isaacsim python $C/train.py --stage c4 --resume prev
uv run --extra isaacsim python $C/train.py --stage c5 --resume prev

# 자동 커리큘럼 (한 번의 학습으로 C1~C5)
uv run --extra isaacsim python $C/train.py --stage c6

# 재생
uv run --extra isaacsim python $C/play.py --stage c4

# TensorBoard
uv run --extra isaacsim tensorboard --logdir logs/rsl_rl/cabinet_curriculum
```

주요 옵션: `--num_envs` (기본 4096), `--max_iterations` (기본 150), `--engine physx|newton` (기본 physx), `--headless`.

## 참고

- 환경과 보상 항, PPO 설정은 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)의 공식 `FrankaCabinetEnvCfg`, `CabinetPPORunnerCfg`(BSD-3-Clause)를 그대로 사용합니다.
- 학습 알고리즘: RSL-RL PPO
