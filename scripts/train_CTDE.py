import os
import sys
import json
import time
import random
import argparse
from dataclasses import dataclass, asdict
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from envs.env import Env
from envs.cost import Cost
from envs.reward import Reward
from envs.wrappers import ActionWrapper
from models.actor import Actor


# =========================================================
# Config
# =========================================================
@dataclass
class SubAgentConfig:
    name: str
    obs_indices: Tuple[int, ...]
    mv_indices: Tuple[int, ...]
    hidden_dim: int = 128


AGENT_CFGS: List[SubAgentConfig] = [
    SubAgentConfig(
        name="agent_0",
        obs_indices=(1, 2, 3, 6, 7, 8, 9),
        mv_indices=(1,),
        hidden_dim=128,
    ),
    SubAgentConfig(
        name="agent_1",
        obs_indices=(21, 23, 24, 25, 26, 27, 28, 11, 12, 13),
        mv_indices=(8,),
        hidden_dim=128,
    ),
    SubAgentConfig(
        name="agent_2",
        obs_indices=(14, 22, 4, 15, 16, 17, 18, 19),
        mv_indices=(6,),
        hidden_dim=128,
    ),
]


@dataclass
class PPOHyperParams:
    # base/original-style
    lr: float = 1e-4

    # separate optimizer mode
    actor_lr: float = 5e-5
    critic_lr: float = 1e-4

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


@dataclass
class AblationConfig:
    variant: str = "base"   # one of: base, obs_only, sepopt, obs_only_sepopt
    delta_mv_max: float = 0.1
    critic_hidden: int = 256

    # if None, inferred from variant
    use_obs_only_critic: Optional[bool] = None
    use_separate_optimizer: Optional[bool] = None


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
# Critics
# =========================================================
class CentralCriticObsAct(nn.Module):
    def __init__(self, joint_obs_dim: int, joint_act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(joint_obs_dim + joint_act_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                gain = 1.0 if m.out_features == 1 else nn.init.calculate_gain("relu")
                nn.init.orthogonal_(m.weight, gain=gain)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, joint_obs: torch.Tensor, joint_act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([joint_obs, joint_act], dim=-1)
        return self.net(x).squeeze(-1)


class CentralCriticObsOnly(nn.Module):
    def __init__(self, joint_obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(joint_obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                gain = 1.0 if m.out_features == 1 else nn.init.calculate_gain("relu")
                nn.init.orthogonal_(m.weight, gain=gain)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, joint_obs: torch.Tensor) -> torch.Tensor:
        return self.net(joint_obs).squeeze(-1)


# =========================================================
# Trainer
# =========================================================
class CTDEAblationTrainer:
    def __init__(
        self,
        actors: List[nn.Module],
        critic: nn.Module,
        use_obs_only_critic: bool,
        use_separate_optimizer: bool,
        device: str = "cpu",
        hp: Optional[PPOHyperParams] = None,
        writer: Optional[SummaryWriter] = None,
    ):
        self.device = torch.device(device)
        self.actors = nn.ModuleList([a.to(self.device) for a in actors])
        self.critic = critic.to(self.device)
        self.use_obs_only_critic = bool(use_obs_only_critic)
        self.use_separate_optimizer = bool(use_separate_optimizer)
        self.hp = hp if hp is not None else PPOHyperParams()
        self.writer = writer
        self.num_agents = 3

        if self.use_separate_optimizer:
            self.actor_opt = optim.Adam(
                [p for a in self.actors for p in a.parameters()],
                lr=self.hp.actor_lr,
            )
            self.critic_opt = optim.Adam(
                self.critic.parameters(),
                lr=self.hp.critic_lr,
            )
            self.opt = None
        else:
            self.opt = optim.Adam(
                [p for a in self.actors for p in a.parameters()] + list(self.critic.parameters()),
                lr=self.hp.lr,
            )
            self.actor_opt = None
            self.critic_opt = None

    def save(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        for i, actor in enumerate(self.actors):
            torch.save(actor.state_dict(), os.path.join(save_dir, f"actor_{i}.pt"))
        torch.save(self.critic.state_dict(), os.path.join(save_dir, "central_critic.pt"))

    def _actor_dist(self, actor: nn.Module, obs: torch.Tensor):
        mu, std = actor(obs)

        if not torch.isfinite(mu).all():
            raise ValueError("Actor mu has NaN/Inf")
        if not torch.isfinite(std).all():
            raise ValueError("Actor std has NaN/Inf")

        std = torch.clamp(std, min=1e-6)
        dist = Normal(mu, std)
        return dist, mu, std

    @torch.no_grad()
    def _sample_from_actor(self, actor: nn.Module, obs: torch.Tensor):
        dist, mu, std = self._actor_dist(actor, obs)
        act = dist.sample()
        act = torch.clamp(act, -1.0, 1.0)
        logp = dist.log_prob(act).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return act, logp, entropy, mu, std

    def _evaluate_actor_actions(self, actor: nn.Module, obs: torch.Tensor, act: torch.Tensor):
        dist, mu, std = self._actor_dist(actor, obs)
        logp = dist.log_prob(act).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return logp, entropy, mu, std

    def _critic_value(self, joint_obs: torch.Tensor, joint_act: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.use_obs_only_critic:
            return self.critic(joint_obs)
        if joint_act is None:
            raise ValueError("joint_act is required when use_obs_only_critic=False")
        return self.critic(joint_obs, joint_act)

    @torch.no_grad()
    def act(self, obs_list: List[np.ndarray]):
        actions_np = []
        logps_np = []
        action_t_list = []

        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]

        for i in range(self.num_agents):
            act_i, logp_i, _, _, _ = self._sample_from_actor(self.actors[i], obs_t_list[i])
            action_t_list.append(act_i)
            actions_np.append(act_i.detach().cpu().numpy().astype(np.float32))
            logps_np.append(float(logp_i.detach().cpu().item()))

        joint_obs_t = torch.cat(obs_t_list, dim=-1).unsqueeze(0)
        if self.use_obs_only_critic:
            value_t = self._critic_value(joint_obs_t)
        else:
            joint_act_t = torch.cat(action_t_list, dim=-1).unsqueeze(0)
            value_t = self._critic_value(joint_obs_t, joint_act_t)

        value_np = float(value_t.detach().cpu().item())
        return actions_np, logps_np, value_np

    @torch.no_grad()
    def value(self, obs_list: List[np.ndarray], act_list: Optional[List[np.ndarray]] = None) -> float:
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]
        joint_obs_t = torch.cat(obs_t_list, dim=-1).unsqueeze(0)

        if self.use_obs_only_critic:
            value_t = self._critic_value(joint_obs_t)
        else:
            if act_list is None:
                raise ValueError("act_list is required when use_obs_only_critic=False")
            act_t_list = [
                torch.as_tensor(act_i, dtype=torch.float32, device=self.device)
                for act_i in act_list
            ]
            joint_act_t = torch.cat(act_t_list, dim=-1).unsqueeze(0)
            value_t = self._critic_value(joint_obs_t, joint_act_t)

        return float(value_t.detach().cpu().item())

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
        actor_rollouts: List[Dict[str, np.ndarray]],
        critic_rollout: Dict[str, np.ndarray],
        last_value: float,
        global_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        if len(actor_rollouts) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actor rollouts, got {len(actor_rollouts)}")

        adv, ret = self._compute_gae(
            rew=critic_rollout["rew"],
            val=critic_rollout["val"],
            done=critic_rollout["done"],
            last_value=float(last_value),
        )

        adv_mean = adv.mean()
        adv_std = adv.std() + 1e-8
        adv_norm = (adv - adv_mean) / adv_std

        obs_list_t = [
            torch.as_tensor(r["obs"], dtype=torch.float32, device=self.device)
            for r in actor_rollouts
        ]
        act_list_t = [
            torch.as_tensor(r["act"], dtype=torch.float32, device=self.device)
            for r in actor_rollouts
        ]
        old_logp_list_t = [
            torch.as_tensor(r["logp"], dtype=torch.float32, device=self.device)
            for r in actor_rollouts
        ]

        joint_obs_t = torch.as_tensor(critic_rollout["joint_obs"], dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv_norm, dtype=torch.float32, device=self.device)

        if not self.use_obs_only_critic:
            joint_act_t = torch.as_tensor(critic_rollout["joint_act"], dtype=torch.float32, device=self.device)
        else:
            joint_act_t = None

        T = joint_obs_t.shape[0]
        inds = np.arange(T)

        actor_loss_sum = 0.0
        critic_loss_sum = 0.0
        entropy_sum = 0.0
        approx_kl_sum = 0.0
        clipfrac_sum = 0.0
        update_count = 0

        per_agent_actor_loss_sum = [0.0 for _ in range(self.num_agents)]
        per_agent_entropy_sum = [0.0 for _ in range(self.num_agents)]
        per_agent_kl_sum = [0.0 for _ in range(self.num_agents)]
        per_agent_clipfrac_sum = [0.0 for _ in range(self.num_agents)]

        critic_value_mean_sum = 0.0
        critic_target_mean_sum = 0.0

        for _ in range(self.hp.n_epochs):
            np.random.shuffle(inds)
            stop_epoch = False

            for start in range(0, T, self.hp.batch_size):
                mb_idx = inds[start:start + self.hp.batch_size]

                mb_obs_list = [x[mb_idx] for x in obs_list_t]
                mb_act_list = [x[mb_idx] for x in act_list_t]
                mb_old_logp_list = [x[mb_idx] for x in old_logp_list_t]

                mb_joint_obs = joint_obs_t[mb_idx]
                mb_ret = ret_t[mb_idx]
                mb_adv = adv_t[mb_idx]
                if joint_act_t is not None:
                    mb_joint_act = joint_act_t[mb_idx]
                else:
                    mb_joint_act = None

                actor_losses = []
                entropies_mean = []
                approx_kls = []
                clipfracs = []

                # ----------
                # critic
                # ----------
                values = self._critic_value(mb_joint_obs, mb_joint_act)
                critic_loss = ((values - mb_ret) ** 2).mean()

                # ----------
                # actors
                # ----------
                for i in range(self.num_agents):
                    new_logp_i, entropy_i, _, _ = self._evaluate_actor_actions(
                        self.actors[i],
                        mb_obs_list[i],
                        mb_act_list[i],
                    )

                    log_ratio_i = new_logp_i - mb_old_logp_list[i]
                    log_ratio_i = torch.clamp(log_ratio_i, -20.0, 20.0)
                    ratio_i = torch.exp(log_ratio_i)

                    surr1_i = ratio_i * mb_adv
                    surr2_i = torch.clamp(
                        ratio_i,
                        1.0 - self.hp.clip_range,
                        1.0 + self.hp.clip_range,
                    ) * mb_adv

                    actor_loss_i = -torch.min(surr1_i, surr2_i).mean()
                    entropy_mean_i = entropy_i.mean()

                    with torch.no_grad():
                        approx_kl_i = (mb_old_logp_list[i] - new_logp_i).mean().item()
                        clipfrac_i = (
                            (torch.abs(ratio_i - 1.0) > self.hp.clip_range)
                            .float()
                            .mean()
                            .item()
                        )

                    actor_losses.append(actor_loss_i)
                    entropies_mean.append(entropy_mean_i)
                    approx_kls.append(float(approx_kl_i))
                    clipfracs.append(float(clipfrac_i))

                actor_loss = torch.stack(actor_losses).mean()
                entropy = torch.stack(entropies_mean).mean()

                if self.use_separate_optimizer:
                    # critic step
                    self.critic_opt.zero_grad(set_to_none=True)
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.hp.max_grad_norm)
                    self.critic_opt.step()

                    # actor step
                    actor_total_loss = actor_loss - self.hp.ent_coef * entropy
                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_total_loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for a in self.actors for p in a.parameters()],
                        self.hp.max_grad_norm,
                    )
                    self.actor_opt.step()
                else:
                    total_loss = actor_loss + self.hp.vf_coef * critic_loss - self.hp.ent_coef * entropy
                    if not torch.isfinite(total_loss).all():
                        raise ValueError(f"loss became NaN/Inf: {total_loss.item()}")
                    self.opt.zero_grad(set_to_none=True)
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(
                        [p for a in self.actors for p in a.parameters()] + list(self.critic.parameters()),
                        self.hp.max_grad_norm,
                    )
                    self.opt.step()

                actor_loss_sum += float(actor_loss.item())
                critic_loss_sum += float(critic_loss.item())
                entropy_sum += float(entropy.item())
                approx_kl_sum += float(np.mean(approx_kls))
                clipfrac_sum += float(np.mean(clipfracs))
                critic_value_mean_sum += float(values.mean().item())
                critic_target_mean_sum += float(mb_ret.mean().item())
                update_count += 1

                for i in range(self.num_agents):
                    per_agent_actor_loss_sum[i] += float(actor_losses[i].item())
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
            "train/adv_mean_raw": float(adv_mean),
            "train/adv_std_raw": float(adv_std),
            "critic/value_mean": critic_value_mean_sum / max(update_count, 1),
            "critic/target_mean": critic_target_mean_sum / max(update_count, 1),
        }

        for i in range(self.num_agents):
            logs[f"agent_{i}/loss_actor"] = per_agent_actor_loss_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/entropy"] = per_agent_entropy_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/approx_kl"] = per_agent_kl_sum[i] / max(update_count, 1)
            logs[f"agent_{i}/clipfrac"] = per_agent_clipfrac_sum[i] / max(update_count, 1)

        if self.writer is not None and global_step is not None:
            for k, v in logs.items():
                self.writer.add_scalar(k, v, global_step)

        return logs


# =========================================================
# Variant logic
# =========================================================
def infer_variant_flags(cfg: AblationConfig):
    if cfg.use_obs_only_critic is None or cfg.use_separate_optimizer is None:
        mapping = {
            "base": (False, False),
            "obs_only": (True, False),
            "sepopt": (False, True),
            "obs_only_sepopt": (True, True),
        }
        if cfg.variant not in mapping:
            raise ValueError(f"Unknown variant: {cfg.variant}")
        v_obs_only, v_sepopt = mapping[cfg.variant]

        if cfg.use_obs_only_critic is None:
            cfg.use_obs_only_critic = v_obs_only
        if cfg.use_separate_optimizer is None:
            cfg.use_separate_optimizer = v_sepopt

    return cfg


# =========================================================
# Train
# =========================================================
def train():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        type=str,
        default="obs_only",
        choices=[ "obs_only", ],
    )
    parser.add_argument("--delta_mv_max", type=float, default=0.3)
    parser.add_argument("--critic_hidden", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total_steps", type=int, default=200000)
    args = parser.parse_args()

    validate_agent_cfgs(AGENT_CFGS)

    ab_cfg = AblationConfig(
        variant=args.variant,
        delta_mv_max=args.delta_mv_max,
        critic_hidden=args.critic_hidden,
    )
    ab_cfg = infer_variant_flags(ab_cfg)

    base_seed = args.seed
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_global_seed(base_seed)

    rl_dt_seconds = 60
    max_steps = 300
    delta_mv_max = ab_cfg.delta_mv_max
    production_index = 17
    warmup_steps = 50
    reset_reward = False
    w1 = 1.0
    w2 = 1.0

    hp = PPOHyperParams(total_steps=args.total_steps)

    run_root = os.path.join(
        PROJECT_ROOT,
        "runs",
        f"ctde_ablation_obs_only_{ab_cfg.variant}_{time.strftime('%Y%m%d_%H%M%S')}",
    )
    os.makedirs(run_root, exist_ok=True)
    writer = SummaryWriter(run_root)

    joint_mv_indices = build_joint_mv_indices(AGENT_CFGS)

    with open(os.path.join(run_root, "config.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": base_seed,
                "ablation_cfg": asdict(ab_cfg),
                "ppo_hp": asdict(hp),
                "agents": [
                    {
                        "name": cfg.name,
                        "obs_indices": list(cfg.obs_indices),
                        "mv_indices": list(cfg.mv_indices),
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

    actors = [
        Actor(obs_dim=obs_dims[i], act_dim=act_dims[i], hidden=AGENT_CFGS[i].hidden_dim)
        for i in range(3)
    ]

    if ab_cfg.use_obs_only_critic:
        central_critic = CentralCriticObsOnly(
            joint_obs_dim=sum(obs_dims),
            hidden=ab_cfg.critic_hidden,
        )
    else:
        central_critic = CentralCriticObsAct(
            joint_obs_dim=sum(obs_dims),
            joint_act_dim=sum(act_dims),
            hidden=ab_cfg.critic_hidden,
        )

    trainer = CTDEAblationTrainer(
        actors=actors,
        critic=central_critic,
        use_obs_only_critic=ab_cfg.use_obs_only_critic,
        use_separate_optimizer=ab_cfg.use_separate_optimizer,
        device=device,
        hp=hp,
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

    while step_count < hp.total_steps:
        it += 1

        actor_rollouts = []
        for cfg in AGENT_CFGS:
            actor_rollouts.append(
                {
                    "obs": np.zeros((hp.rollout_horizon, len(cfg.obs_indices)), dtype=np.float32),
                    "act": np.zeros((hp.rollout_horizon, len(cfg.mv_indices)), dtype=np.float32),
                    "logp": np.zeros((hp.rollout_horizon,), dtype=np.float32),
                }
            )

        critic_rollout = {
            "joint_obs": np.zeros((hp.rollout_horizon, sum(obs_dims)), dtype=np.float32),
            "val": np.zeros((hp.rollout_horizon,), dtype=np.float32),
            "rew": np.zeros((hp.rollout_horizon,), dtype=np.float32),
            "done": np.zeros((hp.rollout_horizon,), dtype=np.float32),
        }
        if not ab_cfg.use_obs_only_critic:
            critic_rollout["joint_act"] = np.zeros((hp.rollout_horizon, sum(act_dims)), dtype=np.float32)

        for t in range(hp.rollout_horizon):
            local_obs_list = []

            for i, cfg in enumerate(AGENT_CFGS):
                raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                obs_rms_list[i].update(raw_obs_i[None, :])
                norm_obs_i = obs_rms_list[i].normalize(raw_obs_i)
                local_obs_list.append(norm_obs_i)

            actions_list, logps_list, value = trainer.act(obs_list=local_obs_list)

            for i in range(3):
                actor_rollouts[i]["obs"][t] = local_obs_list[i]
                actor_rollouts[i]["act"][t] = actions_list[i]
                actor_rollouts[i]["logp"][t] = logps_list[i]

            critic_rollout["joint_obs"][t] = np.concatenate(local_obs_list, axis=0).astype(np.float32)
            critic_rollout["val"][t] = value

            if not ab_cfg.use_obs_only_critic:
                critic_rollout["joint_act"][t] = np.concatenate(
                    [np.asarray(a, dtype=np.float32).reshape(-1) for a in actions_list], axis=0
                ).astype(np.float32)

            joint_action = concat_joint_action(actions_list)
            next_full_obs, reward, terminated, truncated, info = env.step(joint_action)
            done = bool(terminated or truncated)

            critic_rollout["rew"][t] = float(reward)
            critic_rollout["done"][t] = float(done)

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

            if step_count % hp.log_every == 0:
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

            if step_count >= hp.total_steps:
                break

        if final_done:
            last_value = 0.0
        else:
            last_local_obs_list = []
            for i, cfg in enumerate(AGENT_CFGS):
                last_raw_obs_i = full_obs[np.asarray(cfg.obs_indices, dtype=np.int64)].astype(np.float32)
                last_norm_obs_i = obs_rms_list[i].normalize(last_raw_obs_i)
                last_local_obs_list.append(last_norm_obs_i)

            if ab_cfg.use_obs_only_critic:
                last_value = trainer.value(obs_list=last_local_obs_list)
            else:
                last_actions_list, _, _ = trainer.act(obs_list=last_local_obs_list)
                last_value = trainer.value(
                    obs_list=last_local_obs_list,
                    act_list=last_actions_list,
                )

        logs = trainer.update(
            actor_rollouts=actor_rollouts,
            critic_rollout=critic_rollout,
            last_value=last_value,
            global_step=step_count,
        )

        print(
            f"[{ab_cfg.variant}] [it={it:04d}] steps={step_count}/{hp.total_steps} | "
            f"actor={logs['loss/actor']:.4f} | "
            f"critic={logs['loss/critic']:.4f} | "
            f"kl={logs['train/approx_kl']:.6f}"
        )

    trainer.save(run_root)
    save_obs_rms(run_root, AGENT_CFGS, obs_rms_list)
    writer.close()

    print("saved to:", run_root)
    print(f"tensorboard --logdir {os.path.join(PROJECT_ROOT, 'runs')}")


if __name__ == "__main__":
    train()