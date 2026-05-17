import os
import sys
import json
import time
import random
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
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
from models.critic import Critic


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
# PPO Hyperparams
# =========================================================
@dataclass
class PPOHyperParams:
    lr: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 5
    batch_size: int = 256
    rollout_horizon: int = 1024
    total_steps: int = 200_000
    log_every: int = 1000
    target_kl: Optional[float] = None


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
# Trainer
# =========================================================
class HybridActorLocalCriticTrainer:
    def __init__(
        self,
        actor: nn.Module,
        critics: List[nn.Module],
        device: str = "cpu",
        hp: Optional[PPOHyperParams] = None,
        writer: Optional[SummaryWriter] = None,
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.critics = nn.ModuleList([c.to(self.device) for c in critics])
        self.hp = hp if hp is not None else PPOHyperParams()
        self.writer = writer
        self.num_agents = 3

        self.opt = optim.Adam(
            list(self.actor.parameters()) +
            [p for c in self.critics for p in c.parameters()],
            lr=self.hp.lr,
        )

    def save(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(save_dir, "hybrid_actor.pt"))
        for i, critic in enumerate(self.critics):
            torch.save(critic.state_dict(), os.path.join(save_dir, f"critic_{i}.pt"))

    @torch.no_grad()
    def act(self, obs_list: List[np.ndarray], deterministic: bool = False):
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]

        actions_t, logps_t = self.actor.act(obs_t_list, deterministic=deterministic)
        values_t = [self.critics[i](obs_t_list[i]) for i in range(self.num_agents)]

        actions_np = [a.detach().cpu().numpy().astype(np.float32) for a in actions_t]
        logps_np = [float(lp.detach().cpu().item()) for lp in logps_t]
        values_np = [float(v.detach().cpu().item()) for v in values_t]
        return actions_np, logps_np, values_np

    @torch.no_grad()
    def value(self, obs_list: List[np.ndarray]) -> List[float]:
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]
        values_t = [self.critics[i](obs_t_list[i]) for i in range(self.num_agents)]
        return [float(v.detach().cpu().item()) for v in values_t]

    def _compute_gae(
        self,
        rew: np.ndarray,
        val: np.ndarray,
        done: np.ndarray,
        last_value: float,
    ):
        T = rew.shape[0]
        next_values = np.empty_like(val)
        next_values[:-1] = val[1:]
        next_values[-1] = last_value
        next_values = next_values * (1.0 - done)

        deltas = rew + self.hp.gamma * next_values - val

        adv = np.zeros_like(rew, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(T)):
            mask = 1.0 - done[t]
            gae = deltas[t] + self.hp.gamma * self.hp.gae_lambda * mask * gae
            adv[t] = gae

        ret = adv + val
        return adv, ret

    def update(
        self,
        agent_rollouts: List[Dict[str, np.ndarray]],
        last_values: List[float],
        global_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        if len(agent_rollouts) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} rollouts, got {len(agent_rollouts)}")
        if len(last_values) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} last_values, got {len(last_values)}")

        obs_list_np = []
        act_list_np = []
        old_logp_list_np = []
        adv_list_np = []
        ret_list_np = []

        per_agent_adv_mean = []
        per_agent_adv_std = []

        n = None
        for i in range(self.num_agents):
            r = agent_rollouts[i]
            obs_i = r["obs"]
            act_i = r["act"]
            old_logp_i = r["logp"]
            val_i = r["val"]
            rew_i = r["rew"]
            done_i = r["done"]

            if n is None:
                n = obs_i.shape[0]
            elif obs_i.shape[0] != n:
                raise ValueError("All agent rollouts must have same horizon length")

            adv_i, ret_i = self._compute_gae(
                rew=rew_i,
                val=val_i,
                done=done_i,
                last_value=float(last_values[i]),
            )

            adv_mean_i = adv_i.mean()
            adv_std_i = adv_i.std() + 1e-8
            adv_i = (adv_i - adv_mean_i) / adv_std_i

            obs_list_np.append(obs_i)
            act_list_np.append(act_i)
            old_logp_list_np.append(old_logp_i)
            adv_list_np.append(adv_i)
            ret_list_np.append(ret_i)
            per_agent_adv_mean.append(float(adv_mean_i))
            per_agent_adv_std.append(float(adv_std_i))

        obs_list_t = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in obs_list_np]
        act_list_t = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in act_list_np]
        old_logp_list_t = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in old_logp_list_np]
        adv_list_t = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in adv_list_np]
        ret_list_t = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in ret_list_np]

        inds = np.arange(n)

        actor_loss_sum = 0.0
        critic_loss_sum = 0.0
        entropy_sum = 0.0
        approx_kl_sum = 0.0
        clipfrac_sum = 0.0
        update_count = 0

        per_agent_actor_loss_sum = [0.0 for _ in range(self.num_agents)]
        per_agent_critic_loss_sum = [0.0 for _ in range(self.num_agents)]
        per_agent_entropy_sum = [0.0 for _ in range(self.num_agents)]
        per_agent_kl_sum = [0.0 for _ in range(self.num_agents)]
        per_agent_clipfrac_sum = [0.0 for _ in range(self.num_agents)]

        for _ in range(self.hp.n_epochs):
            np.random.shuffle(inds)
            stop_epoch = False

            for start in range(0, n, self.hp.batch_size):
                mb_idx = inds[start:start + self.hp.batch_size]

                mb_obs_list = [x[mb_idx] for x in obs_list_t]
                mb_act_list = [x[mb_idx] for x in act_list_t]
                mb_old_logp_list = [x[mb_idx] for x in old_logp_list_t]
                mb_adv_list = [x[mb_idx] for x in adv_list_t]
                mb_ret_list = [x[mb_idx] for x in ret_list_t]

                new_logp_list, entropy_list, mus, stds = self.actor.evaluate_actions(
                    mb_obs_list,
                    mb_act_list,
                )
                values_list = [self.critics[i](mb_obs_list[i]) for i in range(self.num_agents)]

                actor_losses = []
                critic_losses = []
                entropies_mean = []
                approx_kls = []
                clipfracs = []

                for i in range(self.num_agents):
                    log_ratio_i = new_logp_list[i] - mb_old_logp_list[i]
                    log_ratio_i = torch.clamp(log_ratio_i, -20.0, 20.0)
                    ratio_i = torch.exp(log_ratio_i)

                    surr1_i = ratio_i * mb_adv_list[i]
                    surr2_i = torch.clamp(
                        ratio_i,
                        1.0 - self.hp.clip_range,
                        1.0 + self.hp.clip_range,
                    ) * mb_adv_list[i]
                    actor_loss_i = -torch.min(surr1_i, surr2_i).mean()

                    critic_loss_i = ((values_list[i] - mb_ret_list[i]) ** 2).mean()
                    entropy_i = entropy_list[i].mean()

                    with torch.no_grad():
                        approx_kl_i = (mb_old_logp_list[i] - new_logp_list[i]).mean().item()
                        clipfrac_i = (
                            (torch.abs(ratio_i - 1.0) > self.hp.clip_range)
                            .float()
                            .mean()
                            .item()
                        )

                    actor_losses.append(actor_loss_i)
                    critic_losses.append(critic_loss_i)
                    entropies_mean.append(entropy_i)
                    approx_kls.append(float(approx_kl_i))
                    clipfracs.append(float(clipfrac_i))

                actor_loss = torch.stack(actor_losses).mean()
                critic_loss = torch.stack(critic_losses).mean()
                entropy = torch.stack(entropies_mean).mean()

                loss = (
                    actor_loss
                    + self.hp.vf_coef * critic_loss
                    - self.hp.ent_coef * entropy
                )

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + [p for c in self.critics for p in c.parameters()],
                    self.hp.max_grad_norm,
                )
                self.opt.step()

                actor_loss_sum += float(actor_loss.item())
                critic_loss_sum += float(critic_loss.item())
                entropy_sum += float(entropy.item())
                approx_kl_sum += float(np.mean(approx_kls))
                clipfrac_sum += float(np.mean(clipfracs))
                update_count += 1

                for i in range(self.num_agents):
                    per_agent_actor_loss_sum[i] += float(actor_losses[i].item())
                    per_agent_critic_loss_sum[i] += float(critic_losses[i].item())
                    per_agent_entropy_sum[i] += float(entropies_mean[i].item())
                    per_agent_kl_sum[i] += float(approx_kls[i])
                    per_agent_clipfrac_sum[i] += float(clipfracs[i])

                if self.hp.target_kl is not None and np.mean(approx_kls) > self.hp.target_kl:
                    stop_epoch = True
                    break

            if stop_epoch:
                break

        logs = {
            "loss/actor": actor_loss_sum / max(update_count, 1),
            "loss/critic": critic_loss_sum / max(update_count, 1),
            "loss/entropy": entropy_sum / max(update_count, 1),
            "train/approx_kl": approx_kl_sum / max(update_count, 1),
            "train/clipfrac": clipfrac_sum / max(update_count, 1),
        }

        for i in range(self.num_agents):
            logs[f"agent_{i}/loss_actor"] = per_agent_actor_loss_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/loss_critic"] = per_agent_critic_loss_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/entropy"] = per_agent_entropy_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/approx_kl"] = per_agent_kl_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/clipfrac"] = per_agent_clipfrac_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/adv_mean_raw"] = per_agent_adv_mean[i]
            logs[f"agent_{i}/adv_std_raw"] = per_agent_adv_std[i]

        if self.writer is not None and global_step is not None:
            for k, v in logs.items():
                self.writer.add_scalar(k, v, global_step)

        return logs


# =========================================================
# Train
# =========================================================
def train():
    validate_agent_cfgs(AGENT_CFGS)

    base_seed = 42
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_global_seed(base_seed)

    rl_dt_seconds = 60
    max_steps = 300
    delta_mv_max = 0.3
    production_index = 17
    warmup_steps = 50
    reset_reward = False
    w1 = 1.0
    w2 = 1.0

    ppo_hp = PPOHyperParams()

    run_root = os.path.join(
        PROJECT_ROOT,
        "runs",
        f"hybrid_actor_local_critic_{time.strftime('%Y%m%d_%H%M%S')}",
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
                "ppo_hp": ppo_hp.__dict__,
            },
            f,
            indent=2,
        )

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

    obs_dims = [len(cfg.obs_indices) for cfg in AGENT_CFGS]
    act_dims = [len(cfg.mv_indices) for cfg in AGENT_CFGS]

    actor = HybridActor(
        obs_dims=obs_dims,
        act_dims=act_dims,
        local_obs_hidden_dims=(128,),
        local_obs_out_dim=128,
        shared_obs_hidden_dims=(128,),
        shared_obs_out_dim=128,
        local_action_hidden_dims=(128,),
    )

    critics = [
        Critic(obs_dim=obs_dims[i], encoder_dim=AGENT_CFGS[i].encoder_dim, hidden=AGENT_CFGS[i].hidden_dim)
        for i in range(3)
    ]

    trainer = HybridActorLocalCriticTrainer(
        actor=actor,
        critics=critics,
        device=device,
        hp=ppo_hp,
        writer=writer,
    )

    obs_rms_list = [RunningMeanStd(shape=(obs_dims[i],)) for i in range(3)]

    prod_buf = []
    cost_buf = []
    profit_buf = []
    shutdown_buf = []

    step_count = 0
    it = 0
    final_done = False
    episode_return = 0.0
    episode_len = 0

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

            actions_list, logps_list, values_list = trainer.act(
                obs_list=local_obs_list,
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

            last_values = trainer.value(obs_list=last_local_obs_list)

        logs = trainer.update(
            agent_rollouts=agent_rollouts,
            last_values=last_values,
            global_step=step_count,
        )

        print(
            f"[it={it:04d}] steps={step_count}/{ppo_hp.total_steps} | "
            f"actor={logs['loss/actor']:.4f} | "
            f"critic={logs['loss/critic']:.4f} | "
            f"kl={logs['train/approx_kl']:.6f} | "
            f"a0_kl={logs['agent_0/approx_kl']:.6f} | "
            f"a1_kl={logs['agent_1/approx_kl']:.6f} | "
            f"a2_kl={logs['agent_2/approx_kl']:.6f}"
        )

    trainer.save(run_root)
    save_obs_rms(run_root, AGENT_CFGS, obs_rms_list)
    writer.close()

    print("saved to:", run_root)
    print(f"tensorboard --logdir {os.path.join(PROJECT_ROOT, 'runs')}")


if __name__ == "__main__":
    train()