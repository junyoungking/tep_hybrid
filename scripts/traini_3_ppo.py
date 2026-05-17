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
from models.actor import Actor
from models.critic import Critic
from trainers.ppo_trainer import PPOTrainer, PPOHyperParams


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
# 예시 설정
# 반드시 네 실험 의도에 맞게 수정할 것
# obs_indices는 full_obs에서 뽑는 0-based 인덱스
# mv_indices는 각 agent가 담당하는 MV 인덱스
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
    )

    # -----------------------------------------------------
    # Logging
    # -----------------------------------------------------
    run_root = os.path.join(
        PROJECT_ROOT,
        "runs",
        f"ppo_3agent_{time.strftime('%Y%m%d_%H%M%S')}",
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
    # Models / trainers / RMS
    # -----------------------------------------------------
    trainers: List[PPOTrainer] = []
    obs_rms_list: List[RunningMeanStd] = []

    for cfg in AGENT_CFGS:
        obs_dim = len(cfg.obs_indices)
        act_dim = len(cfg.mv_indices)

        actor = Actor(obs_dim=obs_dim, act_dim=act_dim, hidden=cfg.hidden_dim)
        critic = Critic(obs_dim=obs_dim, encoder_dim=cfg.encoder_dim, hidden=cfg.hidden_dim)

        trainer = PPOTrainer(
            actor=actor,
            critic=critic,
            obs_indices=cfg.obs_indices,
            device=device,
            hp=ppo_hp,
            writer=writer,
        )

        trainers.append(trainer)
        obs_rms_list.append(RunningMeanStd(shape=(obs_dim,)))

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

        # agent별 rollout 버퍼
        rollouts = []
        for cfg in AGENT_CFGS:
            rollouts.append(
                {
                    "obs": np.zeros((ppo_hp.rollout_horizon, len(cfg.obs_indices)), dtype=np.float32),
                    "act": np.zeros((ppo_hp.rollout_horizon, len(cfg.mv_indices)), dtype=np.float32),
                    "logp": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                    "val": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                    "rew": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                    "done": np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32),
                }
            )

        for t in range(ppo_hp.rollout_horizon):
            joint_action_parts: List[np.ndarray] = []

            # ---------------------------------------------
            # 각 agent가 local obs로 action/value 계산
            # ---------------------------------------------
            for i, cfg in enumerate(AGENT_CFGS):
                raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)

                obs_rms_list[i].update(raw_obs_i[None, :])
                norm_obs_i = obs_rms_list[i].normalize(raw_obs_i)

                act_i, logp_i, val_i = trainers[i].act(norm_obs_i)

                rollouts[i]["obs"][t] = norm_obs_i
                rollouts[i]["act"][t] = act_i
                rollouts[i]["logp"][t] = logp_i
                rollouts[i]["val"][t] = val_i

                joint_action_parts.append(act_i)

            # ---------------------------------------------
            # joint action -> env step
            # ---------------------------------------------
            joint_action = concat_joint_action(joint_action_parts)

            next_full_obs, reward, terminated, truncated, info = env.step(joint_action)
            done = bool(terminated or truncated)

            # shared reward / done
            for i in range(len(AGENT_CFGS)):
                rollouts[i]["rew"][t] = float(reward)
                rollouts[i]["done"][t] = float(done)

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

        # ---------------------------------------------
        # 각 agent 따로 bootstrap / update
        # ---------------------------------------------
        logs_all = {}

        for i, cfg in enumerate(AGENT_CFGS):
            if final_done:
                last_value_i = 0.0
            else:
                last_raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                last_norm_obs_i = obs_rms_list[i].normalize(last_raw_obs_i)
                last_value_i = trainers[i].value(last_norm_obs_i)

            logs_i = trainers[i].update(
                obs=rollouts[i]["obs"],
                act=rollouts[i]["act"],
                old_logp=rollouts[i]["logp"],
                val=rollouts[i]["val"],
                rew=rollouts[i]["rew"],
                done=rollouts[i]["done"],
                last_value=last_value_i,
                global_step=step_count,
            )
            logs_all[cfg.name] = logs_i

            # agent별 tensorboard logging
            writer.add_scalar(f"{cfg.name}/loss_actor", logs_i["loss/actor"], step_count)
            writer.add_scalar(f"{cfg.name}/loss_critic", logs_i["loss/critic"], step_count)
            writer.add_scalar(f"{cfg.name}/entropy", logs_i["loss/entropy"], step_count)
            writer.add_scalar(f"{cfg.name}/approx_kl", logs_i["train/approx_kl"], step_count)
            writer.add_scalar(f"{cfg.name}/clipfrac", logs_i["train/clipfrac"], step_count)
            writer.add_scalar(f"{cfg.name}/adv_mean_raw", logs_i["train/adv_mean_raw"], step_count)
            writer.add_scalar(f"{cfg.name}/adv_std_raw", logs_i["train/adv_std_raw"], step_count)

        # ---------------------------------------------
        # Console log
        # ---------------------------------------------
        log_msg = [f"[it={it:04d}] steps={step_count}/{ppo_hp.total_steps}"]
        for cfg in AGENT_CFGS:
            logs_i = logs_all[cfg.name]
            log_msg.append(
                f"{cfg.name}: actor={logs_i['loss/actor']:.4f} "
                f"critic={logs_i['loss/critic']:.4f} "
                f"kl={logs_i['train/approx_kl']:.6f}"
            )
        print(" | ".join(log_msg))

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------
    for i, cfg in enumerate(AGENT_CFGS):
        save_dir_i = os.path.join(run_root, cfg.name)
        trainers[i].save(save_dir_i)

        rms_state_path = os.path.join(save_dir_i, "obs_rms.npz")
        np.savez(
            rms_state_path,
            mean=obs_rms_list[i].mean,
            var=obs_rms_list[i].var,
            count=obs_rms_list[i].count,
        )

    writer.close()

    print("saved to:", run_root)
    print("\nTensorBoard:")
    print(f"tensorboard --logdir {os.path.join(PROJECT_ROOT, 'runs')}")


if __name__ == "__main__":
    train()