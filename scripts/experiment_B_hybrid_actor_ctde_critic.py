"""
Experiment B: Hybrid Actor (shared obs_enhancer) + CTDE Critic (joint obs MLP)
- experiment1.py 와 동일한 구조
- 모델 생성 부분만 다름
- prev_act: CTDECriticWrapper 가 무시하지만 트레이너 인터페이스 호환을 위해 유지
"""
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

# ── 모델 ────────────────────────────────────────────────────────
from models.hybrid_actor import HybridActor
from models.ctde_critic_wrapper import CTDECriticWrapper           # wrapper

# CTDE critic 은 train_CTDE.py 에 정의된 CentralCriticObsOnly 사용
# (또는 별도 파일로 분리돼 있으면 해당 경로로 수정)
from scripts.train_CTDE import CentralCriticObsOnly

# ── 트레이너 (기존 그대로) ──────────────────────────────────────
from trainers.hybrid_gru_ppo_trainer_obs_action_t_1_sepopt_ablation import (
    PPOHyperParams,
    HybridGRUPPOObsOnlySepOptTrainer,
)


# =========================================================
# Config
# =========================================================
@dataclass
class SubAgentConfig:
    name: str
    obs_indices: Tuple[int, ...]
    mv_indices: Tuple[int, ...]


@dataclass
class HybridModelConfig:
    # Hybrid actor 크기 (experiment1.py 와 동일)
    actor_local_hidden: int = 128
    actor_local_out: int = 128
    actor_shared_hidden: int = 128
    actor_shared_out: int = 128
    actor_action_hidden: int = 128

    # CTDE critic MLP 크기
    critic_hidden: int = 256


@dataclass
class ExperimentConfig:
    name: str
    actor_lr: float = 7e-5
    critic_lr: float = 5e-4
    n_epochs: int = 6
    clip_range: float = 0.2
    delta_mv_max: float = 0.2
    baseline: float = -11
    scale: float = 5
    ent_coef: float = 0.0
    target_kl: float = 0.05
    total_steps: int = 200_000
    rollout_horizon: int = 1024
    heads: int = 2


AGENT_CFGS: List[SubAgentConfig] = [
    SubAgentConfig("agent_0", (1, 2, 3, 6, 7, 8, 9), (1,)),
    SubAgentConfig("agent_1", (21, 23, 24, 25, 26, 27, 28, 11, 12, 13), (8,)),
    SubAgentConfig("agent_2", (14, 22, 4, 15, 16, 17, 18, 19), (6,)),
]

MCFG = HybridModelConfig()

EXPERIMENTS: List[ExperimentConfig] = [
    ExperimentConfig(
        name="exp_B_hybrid_actor_ctde_critic",
    )
]


# =========================================================
# Utils (experiment1.py 와 동일)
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
        self.mean  = np.zeros(shape, dtype=np.float64)
        self.var   = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean  = x.mean(axis=0)
        batch_var   = x.var(axis=0)
        batch_count = x.shape[0]
        delta       = batch_mean - self.mean
        tot_count   = self.count + batch_count
        new_mean    = self.mean + delta * batch_count / tot_count
        M2          = (self.var * self.count + batch_var * batch_count
                       + delta ** 2 * self.count * batch_count / tot_count)
        self.mean  = new_mean
        self.var   = M2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0):
        x = np.asarray(x, dtype=np.float64)
        x_norm = (x - self.mean) / (np.sqrt(self.var) + 1e-8)
        return np.clip(x_norm, -clip, clip).astype(np.float32)


def build_joint_mv_indices(cfgs):
    all_mv = []
    for cfg in cfgs:
        all_mv.extend(cfg.mv_indices)
    if len(set(all_mv)) != len(all_mv):
        raise ValueError(f"Overlapping mv_indices: {all_mv}")
    return tuple(all_mv)


def concat_joint_action(action_parts):
    return np.concatenate(
        [np.asarray(a, dtype=np.float32).reshape(-1) for a in action_parts]
    ).astype(np.float32)


def save_obs_rms(run_root, cfgs, obs_rms_list):
    for cfg, rms in zip(cfgs, obs_rms_list):
        np.savez(os.path.join(run_root, f"{cfg.name}_obs_rms.npz"),
                 mean=rms.mean, var=rms.var, count=rms.count)


def make_env(mv_indices, seed, rl_dt_seconds, max_steps, delta_mv_max,
             production_index, warmup_steps, reset_reward, baseline, scale, w1=1.0, w2=1.0):
    base_env  = Env(mv_indices=tuple(mv_indices), rl_dt_seconds=rl_dt_seconds, max_steps=max_steps)
    cost_fn   = Cost(product_flow_index=production_index)
    reward_fn = Reward(cost_fn=cost_fn, production_index=production_index,
                       baseline=baseline, scale=scale)
    env = ActionWrapper(base_env, delta_mv_max=delta_mv_max, reward_fn=reward_fn,
                        reset_reward=reset_reward)
    obs, info = env.reset(seed=seed)
    return env, np.asarray(obs, dtype=np.float32), info


# =========================================================
# Experiment B
# =========================================================
def run_one_experiment(exp_cfg: ExperimentConfig, seed: int = 42):
    device   = "cuda" if torch.cuda.is_available() else "cpu"
    device_t = torch.device(device)
    set_global_seed(seed)

    rl_dt_seconds    = 60
    max_steps        = 300
    production_index = 17
    warmup_steps     = 50
    reset_reward     = False

    ppo_hp = PPOHyperParams(
        actor_lr=exp_cfg.actor_lr,
        critic_lr=exp_cfg.critic_lr,
        gamma=0.99, gae_lambda=0.95,
        clip_range=exp_cfg.clip_range,
        ent_coef=exp_cfg.ent_coef,
        vf_coef=0.5, max_grad_norm=0.5,
        n_epochs=exp_cfg.n_epochs,
        rollout_horizon=exp_cfg.rollout_horizon,
        total_steps=exp_cfg.total_steps,
        log_every=1000,
        target_kl=exp_cfg.target_kl,
    )

    run_root = os.path.join(
        PROJECT_ROOT, "runs",
        f"hybrid_tuning_{exp_cfg.name}_{time.strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(run_root, exist_ok=True)
    writer = SummaryWriter(run_root)

    joint_mv_indices = build_joint_mv_indices(AGENT_CFGS)
    obs_dims = [len(cfg.obs_indices) for cfg in AGENT_CFGS]
    act_dims = [len(cfg.mv_indices)  for cfg in AGENT_CFGS]

    with open(os.path.join(run_root, "config.json"), "w") as f:
        json.dump({
            "seed": seed,
            "ablation": "hybrid_actor_ctde_critic",
            "experiment": asdict(exp_cfg),
            "ppo_hp": ppo_hp.__dict__, "model_cfg": asdict(MCFG),
            "agents": [{"name": c.name, "obs_indices": list(c.obs_indices),
                        "mv_indices": list(c.mv_indices)} for c in AGENT_CFGS],
            "joint_mv_indices": list(joint_mv_indices),
        }, f, indent=2)

    env, full_obs, _ = make_env(
        mv_indices=joint_mv_indices, seed=seed,
        rl_dt_seconds=rl_dt_seconds, max_steps=max_steps,
        delta_mv_max=exp_cfg.delta_mv_max, production_index=production_index,
        warmup_steps=warmup_steps, reset_reward=reset_reward,
        baseline=exp_cfg.baseline, scale=exp_cfg.scale,
    )

    # ── 모델 생성 (Exp B 핵심) ────────────────────────────────────
    # Actor: HybridActor (experiment1.py 와 동일)
    actor = HybridActor(
        obs_dims=obs_dims,
        act_dims=act_dims,
        local_obs_hidden_dims=(MCFG.actor_local_hidden,),
        local_obs_out_dim=MCFG.actor_local_out,
        shared_obs_hidden_dims=(MCFG.actor_shared_hidden,),
        shared_obs_out_dim=MCFG.actor_shared_out,
        local_action_hidden_dims=(MCFG.actor_action_hidden,),
    )

    # Critic: CentralCriticObsOnly → CTDECriticWrapper
    joint_obs_dim = sum(obs_dims)
    ctde_critic = CentralCriticObsOnly(joint_obs_dim=joint_obs_dim, hidden=MCFG.critic_hidden)
    critic = CTDECriticWrapper(ctde_critic, num_agents=len(AGENT_CFGS))
    # ─────────────────────────────────────────────────────────────

    trainer = HybridGRUPPOObsOnlySepOptTrainer(
        actor=actor, critic=critic, device=device, hp=ppo_hp, writer=writer,
    )

    obs_rms_list = [RunningMeanStd(shape=(d,)) for d in obs_dims]
    prod_buf, cost_buf, profit_buf, shutdown_buf = [], [], [], []

    step_count     = 0
    it             = 0
    final_done     = False
    episode_return = 0.0
    episode_len    = 0

    # CTDECriticWrapper.init_hidden() 은 [None, None, None] 반환
    critic_hidden_list = critic.init_hidden(batch_size=1, device=device_t)
    # prev_act: critic 은 무시하지만 트레이너 인터페이스 호환을 위해 유지
    prev_actions = [np.zeros(len(cfg.mv_indices), dtype=np.float32) for cfg in AGENT_CFGS]

    while step_count < ppo_hp.total_steps:
        it += 1

        agent_rollouts = [
            {
                "obs":      np.zeros((ppo_hp.rollout_horizon, obs_dims[i]),  dtype=np.float32),
                "act":      np.zeros((ppo_hp.rollout_horizon, act_dims[i]),  dtype=np.float32),
                "prev_act": np.zeros((ppo_hp.rollout_horizon, act_dims[i]),  dtype=np.float32),
                "logp":     np.zeros((ppo_hp.rollout_horizon,),              dtype=np.float32),
                "val":      np.zeros((ppo_hp.rollout_horizon,),              dtype=np.float32),
                "rew":      np.zeros((ppo_hp.rollout_horizon,),              dtype=np.float32),
                "done":     np.zeros((ppo_hp.rollout_horizon,),              dtype=np.float32),
            }
            for i in range(len(AGENT_CFGS))
        ]

        for t in range(ppo_hp.rollout_horizon):
            local_obs_list = []
            for i, cfg in enumerate(AGENT_CFGS):
                raw = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                obs_rms_list[i].update(raw[None, :])
                local_obs_list.append(obs_rms_list[i].normalize(raw))

            actions_list, logps_list, values_list, critic_hidden_list = trainer.act(
                obs_list=local_obs_list,
                prev_act_list=prev_actions,     # critic 은 무시, 인터페이스 호환용
                critic_hidden_list=critic_hidden_list,
                deterministic=False,
            )

            for i in range(len(AGENT_CFGS)):
                agent_rollouts[i]["obs"][t]      = local_obs_list[i]
                agent_rollouts[i]["act"][t]      = actions_list[i]
                agent_rollouts[i]["prev_act"][t] = prev_actions[i]
                agent_rollouts[i]["logp"][t]     = logps_list[i]
                agent_rollouts[i]["val"][t]      = values_list[i]

            prev_actions = actions_list

            joint_action = concat_joint_action(actions_list)
            next_full_obs, reward, terminated, truncated, info = env.step(joint_action)
            done = bool(terminated or truncated)

            for i in range(len(AGENT_CFGS)):
                agent_rollouts[i]["rew"][t]  = float(reward)
                agent_rollouts[i]["done"][t] = float(done)

            raw_prod     = info.get("raw_prod", None)
            raw_cost     = info.get("raw_cost", None)
            raw_shutdown = float(bool(info.get("shutdown", False)))

            if raw_prod is not None: prod_buf.append(float(raw_prod))
            if raw_cost is not None: cost_buf.append(float(raw_cost))
            if raw_prod is not None and raw_cost is not None:
                profit_buf.append(float(raw_prod) - float(raw_cost))
            shutdown_buf.append(raw_shutdown)

            episode_return += float(reward)
            episode_len    += 1
            full_obs        = np.asarray(next_full_obs, dtype=np.float32)
            step_count     += 1
            final_done      = done

            # CTDECriticWrapper 는 hidden 없으므로 reset 불필요 (no-op)
            # done 시에도 hidden_list = [None, None, None] 그대로

            if step_count % ppo_hp.log_every == 0:
                if prod_buf:     writer.add_scalar("raw/prod",          float(np.mean(prod_buf)),     step_count)
                if cost_buf:     writer.add_scalar("raw/cost",          float(np.mean(cost_buf)),     step_count)
                if profit_buf:   writer.add_scalar("raw/profit",        float(np.mean(profit_buf)),   step_count)
                if shutdown_buf: writer.add_scalar("raw/shutdown_rate", float(np.mean(shutdown_buf)), step_count)
                prod_buf.clear(); cost_buf.clear(); profit_buf.clear(); shutdown_buf.clear()
                writer.flush()

            if done:
                writer.add_scalar("episode/return", episode_return, step_count)
                writer.add_scalar("episode/length",  episode_len,   step_count)
                episode_return = 0.0
                episode_len    = 0
                episode_seed   = seed + step_count
                full_obs, _    = env.reset(seed=episode_seed)
                full_obs       = np.asarray(full_obs, dtype=np.float32)
                # CTDECritic hidden reset 불필요
                critic_hidden_list = critic.init_hidden(batch_size=1, device=device_t)
                prev_actions   = [np.zeros(len(cfg.mv_indices), dtype=np.float32) for cfg in AGENT_CFGS]

            if step_count >= ppo_hp.total_steps:
                break

        if final_done:
            last_values = [0.0] * len(AGENT_CFGS)
        else:
            last_local_obs = []
            for i, cfg in enumerate(AGENT_CFGS):
                raw = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                last_local_obs.append(obs_rms_list[i].normalize(raw))
            last_values, _ = trainer.value(
                obs_list=last_local_obs,
                prev_act_list=prev_actions,
                critic_hidden_list=critic_hidden_list,
            )

        logs = trainer.update(agent_rollouts=agent_rollouts, last_values=last_values,
                              global_step=step_count)
        print(
            f"[ExpB][{exp_cfg.name}] [it={it:04d}] steps={step_count}/{ppo_hp.total_steps} | "
            f"actor={logs['loss/actor']:.4f} | critic={logs['loss/critic']:.4f} | "
            f"kl={logs['train/approx_kl']:.6f}"
        )

    trainer.save(run_root)
    save_obs_rms(run_root, AGENT_CFGS, obs_rms_list)
    writer.close()
    print(f"[done] {exp_cfg.name} -> {run_root}")


def main():
    if any(arg in ("-h", "--help") for arg in sys.argv[1:]):
        print("Usage: python scripts/experiment_B_hybrid_actor_ctde_critic.py")
        print("Runs ablation: hybrid_actor_ctde_critic")
        return

    for exp in EXPERIMENTS:
        run_one_experiment(exp, seed=42)


if __name__ == "__main__":
    main()
