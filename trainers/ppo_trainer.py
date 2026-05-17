import os
from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter


@dataclass
class PPOHyperParams:
    lr: float = 5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.3
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 10
    batch_size: int = 256
    rollout_horizon: int = 1024
    total_steps: int = 200_000
    log_every: int = 1000


class PPOTrainer:
    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        obs_indices,
        device: str = "cpu",
        hp: Optional[PPOHyperParams] = None,
        writer: Optional[SummaryWriter] = None,
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.obs_indices = np.asarray(obs_indices, dtype=np.int64)
        self.hp = hp if hp is not None else PPOHyperParams()
        self.writer = writer

        self.opt = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.hp.lr,
        )

    @torch.no_grad()
    def act(self, obs_np: np.ndarray):
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)

        mu, std = self.actor(obs)
        dist = torch.distributions.Normal(mu, std)

        action = dist.sample()
        action = torch.clamp(action, -1.0, 1.0)

        logp = dist.log_prob(action).sum(dim=-1)
        value = self.critic(obs)

        return (
            action.squeeze(0).cpu().numpy(),
            float(logp.squeeze(0).cpu().item()),
            float(value.squeeze(0).cpu().item()),
        )

    @torch.no_grad()
    def value(self, obs_np: np.ndarray) -> float:
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        value = self.critic(obs)
        return float(value.squeeze(0).cpu().item())

    def save(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(save_dir, "actor.pt"))
        torch.save(self.critic.state_dict(), os.path.join(save_dir, "critic.pt"))

    def load(self, load_dir: str):
        actor_path = os.path.join(load_dir, "actor.pt")
        critic_path = os.path.join(load_dir, "critic.pt")

        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))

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
        obs: np.ndarray,
        act: np.ndarray,
        old_logp: np.ndarray,
        val: np.ndarray,
        rew: np.ndarray,
        done: np.ndarray,
        last_value: float,
        global_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        adv, ret = self._compute_gae(rew, val, done, last_value)

        adv_mean = adv.mean()
        adv_std = adv.std() + 1e-8
        adv = (adv - adv_mean) / adv_std

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act, dtype=torch.float32, device=self.device)
        old_logp_t = torch.as_tensor(old_logp, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)

        n = obs.shape[0]
        inds = np.arange(n)

        actor_loss_sum = 0.0
        critic_loss_sum = 0.0
        entropy_sum = 0.0
        approx_kl_sum = 0.0
        clipfrac_sum = 0.0
        update_count = 0

        for _ in range(self.hp.n_epochs):
            np.random.shuffle(inds)

            for start in range(0, n, self.hp.batch_size):
                mb_idx = inds[start:start + self.hp.batch_size]

                mb_obs = obs_t[mb_idx]
                mb_act = act_t[mb_idx]
                mb_old_logp = old_logp_t[mb_idx]
                mb_adv = adv_t[mb_idx]
                mb_ret = ret_t[mb_idx]

                mu, std = self.actor(mb_obs)
                dist = torch.distributions.Normal(mu, std)

                new_logp = dist.log_prob(mb_act).sum(dim=-1)
                if not torch.isfinite(new_logp).all():
                    raise ValueError("new_logp became NaN/Inf")

                entropy = dist.entropy().sum(dim=-1).mean()

                log_ratio = new_logp - mb_old_logp
                if not torch.isfinite(log_ratio).all():
                    raise ValueError("log_ratio became NaN/Inf")

                log_ratio = torch.clamp(log_ratio, -20.0, 20.0)
                ratio = torch.exp(log_ratio)

                if not torch.isfinite(ratio).all():
                    raise ValueError("ratio overflow -> NaN/Inf")

                surr1 = ratio * mb_adv
                surr2 = torch.clamp(
                    ratio,
                    1.0 - self.hp.clip_range,
                    1.0 + self.hp.clip_range,
                ) * mb_adv
                actor_loss = -torch.min(surr1, surr2).mean()

                values = self.critic(mb_obs)
                critic_loss = ((values - mb_ret) ** 2).mean()

                loss = (
                    actor_loss
                    + self.hp.vf_coef * critic_loss
                    - self.hp.ent_coef * entropy
                )

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.hp.max_grad_norm,
                )
                self.opt.step()

                with torch.no_grad():
                    approx_kl = (mb_old_logp - new_logp).mean().item()
                    clipfrac = (
                        (torch.abs(ratio - 1.0) > self.hp.clip_range)
                        .float()
                        .mean()
                        .item()
                    )

                actor_loss_sum += float(actor_loss.item())
                critic_loss_sum += float(critic_loss.item())
                entropy_sum += float(entropy.item())
                approx_kl_sum += float(approx_kl)
                clipfrac_sum += float(clipfrac)
                update_count += 1

        logs = {
            "loss/actor": actor_loss_sum / max(update_count, 1),
            "loss/critic": critic_loss_sum / max(update_count, 1),
            "loss/entropy": entropy_sum / max(update_count, 1),
            "train/approx_kl": approx_kl_sum / max(update_count, 1),
            "train/clipfrac": clipfrac_sum / max(update_count, 1),
            "train/adv_mean_raw": float(adv_mean),
            "train/adv_std_raw": float(adv_std),
        }

        if self.writer is not None and global_step is not None:
            for k, v in logs.items():
                self.writer.add_scalar(k, v, global_step)

        return logs