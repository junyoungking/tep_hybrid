import os
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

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
    target_kl: Optional[float] = None


class HybridPPOTrainer:
    """
    HybridActor + HybridCritic 용 PPO trainer

    전제:
    - num_agents = 3
    - actor: HybridActor
    - critic: HybridCritic
    - critic은 agent별 value 3개를 반환
    - reward/done은 shared여도 되고, rollout 입력은 agent별로 따로 들어옴

    agent_rollouts 형식:
    [
        {
            "obs":  np.ndarray [T, obs_dim_i],
            "act":  np.ndarray [T, act_dim_i],
            "logp": np.ndarray [T],
            "val":  np.ndarray [T],
            "rew":  np.ndarray [T],
            "done": np.ndarray [T],
        },
        ... x3
    ]
    """

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        device: str = "cpu",
        hp: Optional[PPOHyperParams] = None,
        writer: Optional[SummaryWriter] = None,
    ):
        self.device = torch.device(device)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.hp = hp if hp is not None else PPOHyperParams()
        self.writer = writer

        self.num_agents = 3

        self.opt = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.hp.lr,
        )

    def save(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(save_dir, "hybrid_actor.pt"))
        torch.save(self.critic.state_dict(), os.path.join(save_dir, "hybrid_critic.pt"))

    def load(self, load_dir: str):
        actor_path = os.path.join(load_dir, "hybrid_actor.pt")
        critic_path = os.path.join(load_dir, "hybrid_critic.pt")

        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))

    def _to_tensor_obs_list(self, obs_list: List[np.ndarray]) -> List[torch.Tensor]:
        return [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]

    def _to_tensor_act_list(self, act_list: List[np.ndarray]) -> List[torch.Tensor]:
        return [
            torch.as_tensor(act_i, dtype=torch.float32, device=self.device)
            for act_i in act_list
        ]

    @torch.no_grad()
    def act(self, obs_list: List[np.ndarray], deterministic: bool = False):
        """
        입력:
          obs_list = [obs0, obs1, obs2]
          각 obs_i shape: (obs_dim_i,)

        반환:
          actions_np: List[np.ndarray]  # agent별 action
          logps_np:   List[float]       # agent별 logprob
          values_np:  List[float]       # agent별 value
        """
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")

        obs_t_list = self._to_tensor_obs_list(obs_list)

        actions_t, logps_t = self.actor.act(obs_t_list, deterministic=deterministic)
        values_t = self.critic(obs_t_list, actions_t)

        actions_np = [a.detach().cpu().numpy().astype(np.float32) for a in actions_t]
        logps_np = [float(lp.detach().cpu().item()) for lp in logps_t]
        values_np = [float(v.detach().cpu().item()) for v in values_t]

        return actions_np, logps_np, values_np

    @torch.no_grad()
    def value(self, obs_list: List[np.ndarray], act_list: List[np.ndarray]) -> List[float]:
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")
        if len(act_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(act_list)}")

        obs_t_list = self._to_tensor_obs_list(obs_list)
        act_t_list = self._to_tensor_act_list(act_list)

        values_t = self.critic(obs_t_list, act_t_list)
        values_np = [float(v.detach().cpu().item()) for v in values_t]
        return values_np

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
        """
        입력:
          agent_rollouts: 길이 3 리스트
          last_values: 각 agent bootstrap value

        각 rollout dict:
          obs, act, logp, val, rew, done
        """
        if len(agent_rollouts) != self.num_agents:
            raise ValueError(
                f"Expected {self.num_agents} agent rollouts, got {len(agent_rollouts)}"
            )
        if len(last_values) != self.num_agents:
            raise ValueError(
                f"Expected {self.num_agents} last_values, got {len(last_values)}"
            )

        obs_list_np = []
        act_list_np = []
        old_logp_list_np = []
        adv_list_np = []
        ret_list_np = []

        per_agent_adv_mean = []
        per_agent_adv_std = []

        n = None

        for i in range(self.num_agents):
            rollout_i = agent_rollouts[i]

            required_keys = ["obs", "act", "logp", "val", "rew", "done"]
            for k in required_keys:
                if k not in rollout_i:
                    raise KeyError(f"agent_rollouts[{i}] missing key: {k}")

            obs_i = rollout_i["obs"]
            act_i = rollout_i["act"]
            old_logp_i = rollout_i["logp"]
            val_i = rollout_i["val"]
            rew_i = rollout_i["rew"]
            done_i = rollout_i["done"]

            if n is None:
                n = obs_i.shape[0]
            else:
                if obs_i.shape[0] != n:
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

        obs_list_t = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in obs_list_np
        ]
        act_list_t = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in act_list_np
        ]
        old_logp_list_t = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in old_logp_list_np
        ]
        adv_list_t = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in adv_list_np
        ]
        ret_list_t = [
            torch.as_tensor(x, dtype=torch.float32, device=self.device)
            for x in ret_list_np
        ]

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

                for i in range(self.num_agents):
                    if not torch.isfinite(mb_obs_list[i]).all():
                        raise ValueError(f"mb_obs_list[{i}] has NaN/Inf")
                    if not torch.isfinite(mb_act_list[i]).all():
                        raise ValueError(f"mb_act_list[{i}] has NaN/Inf")
                    if not torch.isfinite(mb_old_logp_list[i]).all():
                        raise ValueError(f"mb_old_logp_list[{i}] has NaN/Inf")
                    if not torch.isfinite(mb_adv_list[i]).all():
                        raise ValueError(f"mb_adv_list[{i}] has NaN/Inf")
                    if not torch.isfinite(mb_ret_list[i]).all():
                        raise ValueError(f"mb_ret_list[{i}] has NaN/Inf")

                new_logp_list, entropy_list, mus, stds = self.actor.evaluate_actions(
                    mb_obs_list,
                    mb_act_list,
                )

                for i in range(self.num_agents):
                    if not torch.isfinite(new_logp_list[i]).all():
                        raise ValueError(f"new_logp_list[{i}] became NaN/Inf")
                    if not torch.isfinite(entropy_list[i]).all():
                        raise ValueError(f"entropy_list[{i}] became NaN/Inf")
                    if not torch.isfinite(mus[i]).all():
                        raise ValueError(f"mus[{i}] became NaN/Inf")
                    if not torch.isfinite(stds[i]).all():
                        raise ValueError(f"stds[{i}] became NaN/Inf")

                values_list = self.critic(mb_obs_list, mb_act_list)

                for i in range(self.num_agents):
                    if not torch.isfinite(values_list[i]).all():
                        raise ValueError(f"values_list[{i}] became NaN/Inf")

                actor_losses = []
                critic_losses = []
                entropies_mean = []
                approx_kls = []
                clipfracs = []

                for i in range(self.num_agents):
                    log_ratio_i = new_logp_list[i] - mb_old_logp_list[i]
                    if not torch.isfinite(log_ratio_i).all():
                        raise ValueError(f"log_ratio_i[{i}] became NaN/Inf")

                    log_ratio_i = torch.clamp(log_ratio_i, -20.0, 20.0)
                    ratio_i = torch.exp(log_ratio_i)

                    if not torch.isfinite(ratio_i).all():
                        raise ValueError(f"ratio_i[{i}] became NaN/Inf")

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

                if not torch.isfinite(loss).all():
                    raise ValueError(f"loss became NaN/Inf: {loss.item()}")

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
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