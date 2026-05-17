import os
import sys
import json
import time
import random
from dataclasses import dataclass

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


# =========================
# Config
# =========================
@dataclass
class AgentConfig:
    obs_indices: tuple = tuple([1,2,3,6,7,8,9,21,23,24,25,26,27,28,11,12,13,14,22,4,15,16,17,18,19])   # full obs
    mv_indices: tuple = tuple([1, 8, 6])               # 예시: 1-based MV index
    encoder_dim: int = 64
    hidden_dim: int = 128


CFG = AgentConfig()


# =========================
# Seed
# =========================
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =========================
# RunningMeanStd
# =========================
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


# =========================
# Env builder
# =========================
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


# =========================
# Train
# =========================
def train():
    # -------------------------
    # Basic setup
    # -------------------------
    base_seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_global_seed(base_seed)

    # -------------------------
    # Env / reward setup
    # -------------------------
    rl_dt_seconds = 60
    max_steps = 300
    delta_mv_max = 0.3
    production_index = 17
    warmup_steps = 50
    reset_reward = False
    w1 = 1.0
    w2 = 1.0

    # -------------------------
    # PPO setup
    # -------------------------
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

    # -------------------------
    # Logging
    # -------------------------
    run_root = os.path.join(
        PROJECT_ROOT,
        "runs",
        f"ppo_single_{time.strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(run_root, exist_ok=True)
    writer = SummaryWriter(run_root)

    with open(os.path.join(run_root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": base_seed,
                "cfg": {
                    "obs_indices": list(CFG.obs_indices),
                    "mv_indices": list(CFG.mv_indices),
                    "encoder_dim": CFG.encoder_dim,
                    "hidden_dim": CFG.hidden_dim,
                },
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

    # -------------------------
    # Env
    # -------------------------
    episode_seed = base_seed
    env, full_obs, _ = make_env(
        mv_indices=CFG.mv_indices,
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

    obs_dim = len(CFG.obs_indices)
    act_dim = len(CFG.mv_indices)

    # -------------------------
    # Models / trainer
    # -------------------------
    actor = Actor(obs_dim=obs_dim, act_dim=act_dim, hidden=CFG.hidden_dim)
    critic = Critic(obs_dim=obs_dim, encoder_dim=CFG.encoder_dim, hidden=CFG.hidden_dim)

    trainer = PPOTrainer(
        actor=actor,
        critic=critic,
        obs_indices=CFG.obs_indices,
        device=device,
        hp=ppo_hp,
        writer=writer,
    )

    obs_rms = RunningMeanStd(shape=(obs_dim,))

    # raw logging buffers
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

        obs_arr = np.zeros((ppo_hp.rollout_horizon, obs_dim), dtype=np.float32)
        act_arr = np.zeros((ppo_hp.rollout_horizon, act_dim), dtype=np.float32)
        logp_arr = np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32)
        val_arr = np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32)
        rew_arr = np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32)
        done_arr = np.zeros((ppo_hp.rollout_horizon,), dtype=np.float32)

        for t in range(ppo_hp.rollout_horizon):
            raw_obs = full_obs[np.asarray(CFG.obs_indices, dtype=np.int64)].astype(np.float32)

            obs_rms.update(raw_obs[None, :])
            norm_obs = obs_rms.normalize(raw_obs)

            action, logp, value = trainer.act(norm_obs)

            next_full_obs, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)

            obs_arr[t] = norm_obs
            act_arr[t] = action
            logp_arr[t] = logp
            val_arr[t] = value
            rew_arr[t] = float(reward)
            done_arr[t] = float(done)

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

        if final_done:
            last_value = 0.0
        else:
            last_raw_obs = full_obs[np.asarray(CFG.obs_indices, dtype=np.int64)].astype(np.float32)
            last_norm_obs = obs_rms.normalize(last_raw_obs)
            last_value = trainer.value(last_norm_obs)

        logs = trainer.update(
            obs=obs_arr,
            act=act_arr,
            old_logp=logp_arr,
            val=val_arr,
            rew=rew_arr,
            done=done_arr,
            last_value=last_value,
            global_step=step_count,
        )

        print(
            f"[it={it:04d}] steps={step_count}/{ppo_hp.total_steps} | "
            f"actor={logs['loss/actor']:.4f} | "
            f"critic={logs['loss/critic']:.4f} | "
            f"kl={logs['train/approx_kl']:.6f}"
        )

    trainer.save(run_root)
    writer.close()

    print("saved to:", run_root)
    print("\nTensorBoard:")
    print(f"tensorboard --logdir {os.path.join(PROJECT_ROOT, 'runs')}")


if __name__ == "__main__":
    train()