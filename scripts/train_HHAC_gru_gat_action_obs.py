import os
import sys
import json
import time
import random
from dataclasses import dataclass, asdict
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.env import Env
from envs.cost import Cost
from envs.reward import Reward
from envs.wrappers import ActionWrapper

from models.hybrid_actor import HybridActor
from models.hybrid_intention_gru_1layer_gat_obs_action_1value_critic import (
    HybridIntentionGRUGATActionEncoderCritic,
)
from trainers.hybrid_gru_ppo_trainer_obs_action_sepopt import (
    PPOHyperParams,
    HybridGRUPPOActionEncoderSepOptTrainer,
)


# =========================================================
# Agent / Model Config
# =========================================================
@dataclass
class SubAgentConfig:
    name: str
    obs_indices: Tuple[int, ...]
    mv_indices: Tuple[int, ...]


@dataclass
class HybridModelConfig:
    actor_local_hidden: int = 128
    actor_local_out: int = 128
    actor_shared_hidden: int = 128
    actor_shared_out: int = 128
    actor_action_hidden: int = 128

    critic_local_obs_hidden: int = 128
    critic_local_obs_out: int = 128

    critic_local_action_hidden: int = 64
    critic_local_action_out: int = 64

    critic_local_fuse_hidden: int = 128
    critic_local_fuse_out: int = 128

    critic_gru_hidden: int = 128
    critic_gru_layers: int = 1

    critic_gat_hidden: int = 128
    critic_gat_heads: int = 2
    critic_readout_hidden: int = 128
    critic_readout_dim: int = 128
    critic_value_hidden: int = 64

    critic_use_self_loops: bool = True
    critic_gat_dropout: float = 0.0


@dataclass
class ExperimentConfig:
    name: str
    actor_lr: float = 7e-5
    critic_lr: float = 1e-4
    n_epochs: int = 4
    clip_range: float = 0.2
    delta_mv_max: float = 0.2
    baseline: float = -11
    scale: float = 5
    ent_coef: float = 0.0
    target_kl: float = 0.01
    total_steps: int = 200_000
    rollout_horizon: int = 512
    heads: int = 2


AGENT_CFGS: List[SubAgentConfig] = [
    SubAgentConfig("agent_0", (1, 2, 3, 6, 7, 8, 9), (1,)),
    SubAgentConfig("agent_1", (21, 23, 24, 25, 26, 27, 28, 11, 12, 13), (8,)),
    SubAgentConfig("agent_2", (14, 22, 4, 15, 16, 17, 18, 19), (6,)),
]

MCFG = HybridModelConfig()


# =========================================================
# Experiments
# =========================================================
EXPERIMENTS: List[ExperimentConfig] = [
    ExperimentConfig(
        name="gru_gat_action_encoder_value",
        actor_lr=7e-5,
        critic_lr=1e-4,
        n_epochs=4,
        clip_range=0.2,
        delta_mv_max=0.2,
        baseline=-11,
        scale=5,
        ent_coef=0.1,
        target_kl=None,
        total_steps=200_000,
        rollout_horizon=1024,
        heads=1,
    )
]


# =========================================================
# Utils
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


def save_obs_rms(run_root: str, cfgs: List[SubAgentConfig], obs_rms_list: List[RunningMeanStd]):
    for cfg, rms in zip(cfgs, obs_rms_list):
        save_path = os.path.join(run_root, f"{cfg.name}_obs_rms.npz")
        np.savez(save_path, mean=rms.mean, var=rms.var, count=rms.count)


def make_env(
    mv_indices,
    seed: int,
    rl_dt_seconds: int,
    max_steps: int,
    delta_mv_max: float,
    production_index: int,
    warmup_steps: int,
    reset_reward: bool,
    baseline: float,
    scale: float,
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
        baseline=baseline,
        scale=scale,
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
# Single experiment
# =========================================================
def run_one_experiment(exp_cfg: ExperimentConfig, seed: int = 42):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_t = torch.device(device)
    set_global_seed(seed)

    rl_dt_seconds = 60
    max_steps = 300
    production_index = 17
    warmup_steps = 50
    reset_reward = False
    w1 = 1.0
    w2 = 1.0

    ppo_hp = PPOHyperParams(
        actor_lr=exp_cfg.actor_lr,
        critic_lr=exp_cfg.critic_lr,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=exp_cfg.clip_range,
        ent_coef=exp_cfg.ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        n_epochs=exp_cfg.n_epochs,
        rollout_horizon=exp_cfg.rollout_horizon,
        total_steps=exp_cfg.total_steps,
        log_every=1000,
        target_kl=exp_cfg.target_kl,
    )

    run_root = os.path.join(
        PROJECT_ROOT,
        "runs",
        f"hybrid_tuning_{exp_cfg.name}_{time.strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(run_root, exist_ok=True)
    writer = SummaryWriter(run_root)

    joint_mv_indices = build_joint_mv_indices(AGENT_CFGS)

    with open(os.path.join(run_root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "experiment": asdict(exp_cfg),
                "ppo_hp": ppo_hp.__dict__,
                "model_cfg": asdict(MCFG),
                "agents": [
                    {
                        "name": cfg.name,
                        "obs_indices": list(cfg.obs_indices),
                        "mv_indices": list(cfg.mv_indices),
                    }
                    for cfg in AGENT_CFGS
                ],
                "joint_mv_indices": list(joint_mv_indices),
            },
            f,
            indent=2,
        )

    episode_seed = seed
    env, full_obs, _ = make_env(
        mv_indices=joint_mv_indices,
        seed=episode_seed,
        rl_dt_seconds=rl_dt_seconds,
        max_steps=max_steps,
        delta_mv_max=exp_cfg.delta_mv_max,
        production_index=production_index,
        warmup_steps=warmup_steps,
        reset_reward=reset_reward,
        baseline=exp_cfg.baseline,
        scale=exp_cfg.scale,
        w1=w1,
        w2=w2,
    )

    obs_dims = [len(cfg.obs_indices) for cfg in AGENT_CFGS]
    act_dims = [len(cfg.mv_indices) for cfg in AGENT_CFGS]

    actor = HybridActor(
        obs_dims=obs_dims,
        act_dims=act_dims,
        local_obs_hidden_dims=(MCFG.actor_local_hidden,),
        local_obs_out_dim=MCFG.actor_local_out,
        shared_obs_hidden_dims=(MCFG.actor_shared_hidden,),
        shared_obs_out_dim=MCFG.actor_shared_out,
        local_action_hidden_dims=(MCFG.actor_action_hidden,),
    )

    critic = HybridIntentionGRUGATActionEncoderCritic(
        obs_dims=obs_dims,
        act_dims=act_dims,
        local_obs_hidden_dims=(MCFG.critic_local_obs_hidden,),
        local_obs_out_dim=MCFG.critic_local_obs_out,
        local_action_hidden_dims=(MCFG.critic_local_action_hidden,),
        local_action_out_dim=MCFG.critic_local_action_out,
        local_fuse_hidden_dims=(MCFG.critic_local_fuse_hidden,),
        local_fuse_out_dim=MCFG.critic_local_fuse_out,
        gru_hidden_dim=MCFG.critic_gru_hidden,
        gru_num_layers=MCFG.critic_gru_layers,
        gat_hidden_dim=MCFG.critic_gat_hidden,
        gat_heads=exp_cfg.heads,
        readout_hidden_dims=(MCFG.critic_readout_hidden,),
        readout_dim=MCFG.critic_readout_dim,
        local_value_hidden_dims=(MCFG.critic_value_hidden,),
        use_self_loops=MCFG.critic_use_self_loops,
        gat_dropout=MCFG.critic_gat_dropout,
    )

    trainer = HybridGRUPPOActionEncoderSepOptTrainer(
        actor=actor,
        critic=critic,
        device=device,
        hp=ppo_hp,
        writer=writer,
    )

    obs_rms_list: List[RunningMeanStd] = [
        RunningMeanStd(shape=(obs_dim,))
        for obs_dim in obs_dims
    ]

    prod_buf, cost_buf, profit_buf, shutdown_buf = [], [], [], []

    step_count = 0
    it = 0
    final_done = False
    episode_return = 0.0
    episode_len = 0

    critic_hidden_list = critic.init_hidden(batch_size=1, device=device_t)

    while step_count < ppo_hp.total_steps:
        it += 1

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

        for t in range(ppo_hp.rollout_horizon):
            local_obs_list = []

            for i, cfg in enumerate(AGENT_CFGS):
                raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                obs_rms_list[i].update(raw_obs_i[None, :])
                norm_obs_i = obs_rms_list[i].normalize(raw_obs_i)
                local_obs_list.append(norm_obs_i)

            actions_list, logps_list, values_list, critic_hidden_list = trainer.act(
                obs_list=local_obs_list,
                critic_hidden_list=critic_hidden_list,
                deterministic=False,
            )

            for i in range(3):
                agent_rollouts[i]["obs"][t] = local_obs_list[i]
                agent_rollouts[i]["act"][t] = actions_list[i]
                agent_rollouts[i]["logp"][t] = logps_list[i]
                agent_rollouts[i]["val"][t] = values_list[i]

            joint_action = concat_joint_action(actions_list)
            next_full_obs, reward, terminated, truncated, info = env.step(joint_action)
            done = bool(terminated or truncated)

            for i in range(3):
                agent_rollouts[i]["rew"][t] = float(reward)
                agent_rollouts[i]["done"][t] = float(done)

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

            if done:
                done_t = torch.tensor(True, device=device_t)
                critic_hidden_list = critic.reset_hidden_by_done(critic_hidden_list, done_t)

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
                writer.add_scalar("episode/return", episode_return, step_count)
                writer.add_scalar("episode/length", episode_len, step_count)

                episode_return = 0.0
                episode_len = 0

                episode_seed += 1
                full_obs, _ = env.reset(seed=episode_seed)
                full_obs = np.asarray(full_obs, dtype=np.float32)
                critic_hidden_list = critic.init_hidden(batch_size=1, device=device_t)

            if step_count >= ppo_hp.total_steps:
                break

        if final_done:
            last_values = [0.0, 0.0, 0.0]
        else:
            last_local_obs_list = []
            for i, cfg in enumerate(AGENT_CFGS):
                last_raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                last_norm_obs_i = obs_rms_list[i].normalize(last_raw_obs_i)
                last_local_obs_list.append(last_norm_obs_i)

            last_values, _ = trainer.value(
                obs_list=last_local_obs_list,
                critic_hidden_list=critic_hidden_list,
                deterministic=False,
            )

        logs = trainer.update(
            agent_rollouts=agent_rollouts,
            last_values=last_values,
            global_step=step_count,
        )

        print(
            f"[{exp_cfg.name}] [it={it:04d}] steps={step_count}/{ppo_hp.total_steps} | "
            f"actor={logs['loss/actor']:.4f} | "
            f"critic={logs['loss/critic']:.4f} | "
            f"kl={logs['train/approx_kl']:.6f}"
        )

    trainer.save(run_root)
    save_obs_rms(run_root, AGENT_CFGS, obs_rms_list)
    writer.close()

    print(f"[done] {exp_cfg.name} -> {run_root}")


# =========================================================
# Main
# =========================================================
def main():
    seed = 42
    for exp in EXPERIMENTS:
        run_one_experiment(exp, seed=seed)


if __name__ == "__main__":
    main()