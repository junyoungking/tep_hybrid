import os
import sys
import json
import time
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

# 프로젝트 루트를 import path에 추가
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.env import Env
from envs.cost import Cost
from envs.reward import Reward
from envs.wrappers import ActionWrapper
from models.hybrid_actor import HybridActor
from models.hybrid_critic import HybridCritic
from trainers.hybrid_ppo_trainer import PPOHyperParams, HybridPPOTrainer


# =========================================================
# Config
# =========================================================
@dataclass
class SubAgentConfig:
    name: str
    obs_indices: Tuple[int, ...]   # 0-based obs index
    mv_indices: Tuple[int, ...]    # env.py 기준 MV index
    encoder_dim: int = 64
    hidden_dim: int = 128


# ---------------------------------------------------------
# 반드시 네 실험 목적에 맞게 수정
# obs_indices: full_obs에서 agent별로 참조할 관측 인덱스
# mv_indices : agent별 담당 MV 인덱스
# 세 agent의 mv_indices는 서로 겹치면 안 됨
# ---------------------------------------------------------
AGENT_CFGS: List[SubAgentConfig] = [
    SubAgentConfig(
        name="reactor",
        obs_indices=(1,2,3,6,7,8,9,21,23,24,25,26,27,28),
        mv_indices=(1,),
        encoder_dim=64,
        hidden_dim=128,
    ),
    SubAgentConfig(
        name="seperator",
        obs_indices=(11, 12, 13, 14, 22),
        mv_indices=(6,),
        encoder_dim=64,
        hidden_dim=128,
    ),
    SubAgentConfig(
        name="stripper",
        obs_indices=(4, 15, 16, 17, 18, 19),
        mv_indices=(8,),
        encoder_dim=64,
        hidden_dim=128,
    ),
]


# =========================================================
# Seed
# =========================================================
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


# =========================================================
# RunningMeanStd
# agent별 local obs normalization
# =========================================================
class RunningMeanStd:
    def __init__(self, shape, eps=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        new_var = M2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0):
        x = np.asarray(x, dtype=np.float64)
        x_norm = (x - self.mean) / (np.sqrt(self.var) + 1e-8)
        x_norm = np.clip(x_norm, -clip, clip)
        return x_norm.astype(np.float32)

    def state_dict(self):
        return {
            "mean": self.mean,
            "var": self.var,
            "count": self.count,
        }

    def load_state_dict(self, state):
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


# =========================================================
# Helpers
# =========================================================
def build_joint_mv_indices(agent_cfgs: List[SubAgentConfig]) -> Tuple[int, ...]:
    all_mv = []
    for cfg in agent_cfgs:
        all_mv.extend(cfg.mv_indices)

    if len(set(all_mv)) != len(all_mv):
        raise ValueError(f"Overlapping mv_indices are not allowed: {all_mv}")

    return tuple(all_mv)


def concat_joint_action(action_parts: List[np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [np.asarray(a, dtype=np.float32).reshape(-1) for a in action_parts],
        axis=0,
    ).astype(np.float32)


def validate_agent_cfgs(agent_cfgs: List[SubAgentConfig]):
    if len(agent_cfgs) != 3:
        raise ValueError(f"This script expects exactly 3 agents, got {len(agent_cfgs)}")

    for cfg in agent_cfgs:
        if len(cfg.obs_indices) == 0:
            raise ValueError(f"{cfg.name}: obs_indices is empty")
        if len(cfg.mv_indices) == 0:
            raise ValueError(f"{cfg.name}: mv_indices is empty")

    _ = build_joint_mv_indices(agent_cfgs)


def save_obs_rms(run_root: str, cfgs: List[SubAgentConfig], obs_rms_list: List[RunningMeanStd]):
    for cfg, rms in zip(cfgs, obs_rms_list):
        save_path = os.path.join(run_root, f"{cfg.name}_obs_rms.npz")
        np.savez(
            save_path,
            mean=rms.mean,
            var=rms.var,
            count=rms.count,
        )


# =========================================================
# Env builder
# =========================================================
def make_env(
    mv_indices,
    seed: int,
    rl_dt_seconds: int,
    max_steps: int,
    delta_mv_max: float,
    production_index: int,
    warmup_steps: int,
    reset_reward: bool,
    w1: float = 1.0,
    w2: float = 1.0,
):
    base_env = Env(
        mv_indices=tuple(mv_indices),
        rl_dt_seconds=rl_dt_seconds,
        max_steps=max_steps,
    )

    cost_fn = Cost(product_flow_index=production_index)
    reward_fn = Reward(
        cost_fn=cost_fn,
        production_index=production_index,
        warmup_steps=warmup_steps,
        w1=w1,
        w2=w2,
    )

    env = ActionWrapper(
        base_env,
        delta_mv_max=delta_mv_max,
        reward_fn=reward_fn,
        reset_reward=reset_reward,
    )

    obs, info = env.reset(seed=seed)
    return env, np.asarray(obs, dtype=np.float32), info


# =========================================================
# Train
# =========================================================
def train():
    validate_agent_cfgs(AGENT_CFGS)

    # -----------------------------------------------------
    # Basic setup
    # -----------------------------------------------------
    base_seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_global_seed(base_seed)

    # -----------------------------------------------------
    # Env / reward setup
    # -----------------------------------------------------
    rl_dt_seconds = 60
    max_steps = 300
    delta_mv_max = 0.3
    production_index = 17
    warmup_steps = 50
    reset_reward = False
    w1 = 1.0
    w2 = 1.0

    # -----------------------------------------------------
    # PPO setup
    # -----------------------------------------------------
    ppo_hp = PPOHyperParams(
        lr=5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.3,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        n_epochs=10,
        batch_size=256,
        rollout_horizon=1024,
        total_steps=200_000,
        log_every=1000,
        target_kl=None,
    )

    # -----------------------------------------------------
    # Logging
    # -----------------------------------------------------
    run_root = os.path.join(
        PROJECT_ROOT,
        "runs",
        f"hybrid_3agent_{time.strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(run_root, exist_ok=True)
    writer = SummaryWriter(run_root)

    joint_mv_indices = build_joint_mv_indices(AGENT_CFGS)

    with open(os.path.join(run_root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": base_seed,
                "agents": [
                    {
                        "name": cfg.name,
                        "obs_indices": list(cfg.obs_indices),
                        "mv_indices": list(cfg.mv_indices),
                        "encoder_dim": cfg.encoder_dim,
                        "hidden_dim": cfg.hidden_dim,
                    }
                    for cfg in AGENT_CFGS
                ],
                "joint_mv_indices": list(joint_mv_indices),
                "env": {
                    "rl_dt_seconds": rl_dt_seconds,
                    "max_steps": max_steps,
                    "delta_mv_max": delta_mv_max,
                },
                "reward": {
                    "production_index": production_index,
                    "warmup_steps": warmup_steps,
                    "reset_reward": reset_reward,
                    "w1": w1,
                    "w2": w2,
                },
                "ppo_hp": {
                    "lr": ppo_hp.lr,
                    "gamma": ppo_hp.gamma,
                    "gae_lambda": ppo_hp.gae_lambda,
                    "clip_range": ppo_hp.clip_range,
                    "ent_coef": ppo_hp.ent_coef,
                    "vf_coef": ppo_hp.vf_coef,
                    "max_grad_norm": ppo_hp.max_grad_norm,
                    "n_epochs": ppo_hp.n_epochs,
                    "batch_size": ppo_hp.batch_size,
                    "rollout_horizon": ppo_hp.rollout_horizon,
                    "total_steps": ppo_hp.total_steps,
                    "log_every": ppo_hp.log_every,
                    "target_kl": ppo_hp.target_kl,
                },
                "hybrid_actor": {
                    "local_obs_hidden_dims": [128],
                    "local_obs_out_dim": 128,
                    "shared_obs_hidden_dims": [128],
                    "shared_obs_out_dim": 128,
                    "local_action_hidden_dims": [128],
                },
                "hybrid_critic": {
                    "local_pre_hidden_dims": [128],
                    "local_pre_out_dim": 128,
                    "shared_intention_hidden_dims": [128],
                    "intention_dim": 128,
                    "shared_agg_hidden_dims": [128],
                    "agg_out_dim": 128,
                    "shared_critic_hidden_dims": [128],
                    "shared_critic_out_dim": 128,
                    "local_value_hidden_dims": [64],
                },
            },
            f,
            indent=2,
        )

    # -----------------------------------------------------
    # Env
    # -----------------------------------------------------
    episode_seed = base_seed
    env, full_obs, _ = make_env(
        mv_indices=joint_mv_indices,
        seed=episode_seed,
        rl_dt_seconds=rl_dt_seconds,
        max_steps=max_steps,
        delta_mv_max=delta_mv_max,
        production_index=production_index,
        warmup_steps=warmup_steps,
        reset_reward=reset_reward,
        w1=w1,
        w2=w2,
    )

    # -----------------------------------------------------
    # Obs / Act dims
    # -----------------------------------------------------
    obs_dims = [len(cfg.obs_indices) for cfg in AGENT_CFGS]
    act_dims = [len(cfg.mv_indices) for cfg in AGENT_CFGS]

    # -----------------------------------------------------
    # Hybrid models
    # -----------------------------------------------------
    actor = HybridActor(
        obs_dims=obs_dims,
        act_dims=act_dims,
        local_obs_hidden_dims=(128,),
        local_obs_out_dim=128,
        shared_obs_hidden_dims=(128,),
        shared_obs_out_dim=128,
        local_action_hidden_dims=(128,),
    )

    critic = HybridCritic(
        obs_dims=obs_dims,
        act_dims=act_dims,
        local_pre_hidden_dims=(128,),
        local_pre_out_dim=128,
        shared_intention_hidden_dims=(128,),
        intention_dim=128,
        shared_agg_hidden_dims=(128,),
        agg_out_dim=128,
        shared_critic_hidden_dims=(128,),
        shared_critic_out_dim=128,
        local_value_hidden_dims=(64,),
    )

    trainer = HybridPPOTrainer(
        actor=actor,
        critic=critic,
        device=device,
        hp=ppo_hp,
        writer=writer,
    )

    # -----------------------------------------------------
    # agent별 local obs normalization
    # -----------------------------------------------------
    obs_rms_list: List[RunningMeanStd] = [
        RunningMeanStd(shape=(obs_dim,))
        for obs_dim in obs_dims
    ]

    # -----------------------------------------------------
    # Logging buffers
    # -----------------------------------------------------
    prod_buf = []
    cost_buf = []
    profit_buf = []
    shutdown_buf = []

    step_count = 0
    it = 0
    final_done = False
    episode_return = 0.0
    episode_len = 0
    episode_idx = 0

    while step_count < ppo_hp.total_steps:
        it += 1

        # agent별 rollout buffer
        agent_rollouts = []
        for cfg in AGENT_CFGS:
            agent_rollouts.append(
                {
                    "obs": np.zeros((ppo_hp.rollout_horizon, len(cfg.obs_indices)), dtype=np.float32),
                    "act": np.zeros((ppo_hp.rollout_horizon, len(cfg.mv_indices)), dtype=np.float32),
                    "logp": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                    "val": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                    "rew": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                    "done": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                }
            )

        # -------------------------------------------------
        # rollout collection
        # -------------------------------------------------
        for t in range(ppo_hp.rollout_horizon):
            local_obs_list = []

            # 1) agent별 local obs 추출 + normalization
            for i, cfg in enumerate(AGENT_CFGS):
                raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                obs_rms_list[i].update(raw_obs_i[None, :])
                norm_obs_i = obs_rms_list[i].normalize(raw_obs_i)
                local_obs_list.append(norm_obs_i)

            # 2) hybrid actor/critic로 action, logp, value 계산
            actions_list, logps_list, values_list = trainer.act(
                obs_list=local_obs_list,
                deterministic=False,
            )

            # 3) rollout 저장
            for i in range(3):
                agent_rollouts[i]["obs"][t] = local_obs_list[i]
                agent_rollouts[i]["act"][t] = actions_list[i]
                agent_rollouts[i]["logp"][t] = logps_list[i]
                agent_rollouts[i]["val"][t] = values_list[i]

            # 4) joint action 생성 후 env step
            joint_action = concat_joint_action(actions_list)

            next_full_obs, reward, terminated, truncated, info = env.step(joint_action)
            done = bool(terminated or truncated)

            # 5) shared reward/done를 agent별로 동일 저장
            for i in range(3):
                agent_rollouts[i]["rew"][t] = float(reward)
                agent_rollouts[i]["done"][t] = float(done)

            # raw metrics
            raw_prod = info.get("raw_prod", None)
            raw_cost = info.get("raw_cost", None)
            raw_shutdown = float(bool(info.get("shutdown", False)))

            if raw_prod is not None:
                prod_buf.append(float(raw_prod))
            if raw_cost is not None:
                cost_buf.append(float(raw_cost))
                if raw_prod is not None:
                    profit_buf.append(float(raw_prod) - float(raw_cost))
            shutdown_buf.append(raw_shutdown)

            episode_return += float(reward)
            episode_len += 1

            full_obs = np.asarray(next_full_obs, dtype=np.float32)
            step_count += 1
            final_done = done

            if step_count % ppo_hp.log_every == 0:
                if len(prod_buf) > 0:
                    writer.add_scalar("raw/prod", float(np.mean(prod_buf)), step_count)
                if len(cost_buf) > 0:
                    writer.add_scalar("raw/cost", float(np.mean(cost_buf)), step_count)
                if len(profit_buf) > 0:
                    writer.add_scalar("raw/profit", float(np.mean(profit_buf)), step_count)
                if len(shutdown_buf) > 0:
                    writer.add_scalar("raw/shutdown_rate", float(np.mean(shutdown_buf)), step_count)

                prod_buf.clear()
                cost_buf.clear()
                profit_buf.clear()
                shutdown_buf.clear()
                writer.flush()

            if done:
                episode_idx += 1
                writer.add_scalar("episode/return", episode_return, step_count)
                writer.add_scalar("episode/length", episode_len, step_count)

                episode_return = 0.0
                episode_len = 0

                episode_seed += 1
                full_obs, _ = env.reset(seed=episode_seed)
                full_obs = np.asarray(full_obs, dtype=np.float32)

            if step_count >= ppo_hp.total_steps:
                break

        # -------------------------------------------------
        # bootstrap last values
        # critic은 obs + action을 받으므로, 마지막 obs에서 deterministic action 생성 후 value 계산
        # -------------------------------------------------
        if final_done:
            last_values = [0.0, 0.0, 0.0]
        else:
            last_local_obs_list = []
            for i, cfg in enumerate(AGENT_CFGS):
                last_raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                last_norm_obs_i = obs_rms_list[i].normalize(last_raw_obs_i)
                last_local_obs_list.append(last_norm_obs_i)

            last_actions_list, _, _ = trainer.act(
                obs_list=last_local_obs_list,
                deterministic=True,
            )
            last_values = trainer.value(
                obs_list=last_local_obs_list,
                act_list=last_actions_list,
            )

        # -------------------------------------------------
        # update
        # -------------------------------------------------
        logs = trainer.update(
            agent_rollouts=agent_rollouts,
            last_values=last_values,
            global_step=step_count,
        )

        # -------------------------------------------------
        # Console log
        # -------------------------------------------------
        print(
            f"[it={it:04d}] steps={step_count}/{ppo_hp.total_steps} | "
            f"actor={logs['loss/actor']:.4f} | "
            f"critic={logs['loss/critic']:.4f} | "
            f"kl={logs['train/approx_kl']:.6f} | "
            f"a0_kl={logs['agent_0/approx_kl']:.6f} | "
            f"a1_kl={logs['agent_1/approx_kl']:.6f} | "
            f"a2_kl={logs['agent_2/approx_kl']:.6f}"
        )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------
    trainer.save(run_root)
    save_obs_rms(run_root, AGENT_CFGS, obs_rms_list)

    writer.close()

    print("saved to:", run_root)
    print("\nTensorBoard:")
    print(f"tensorboard --logdir {os.path.join(PROJECT_ROOT, 'runs')}")


if __name__ == "__main__":
    train()