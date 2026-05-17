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
    lr: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 4
    batch_size: int = 0          # GRU full-sequence 버전에서는 사용 안 함
    rollout_horizon: int = 512
    total_steps: int = 200_000
    log_every: int = 1000
    target_kl: Optional[float] = None


class HybridGRUPPOTrainer:
    """
    HybridActor + HybridIntentionGRUCritic 용 PPO trainer

    현재 버전 특징:
    - 3 agents 고정
    - actor는 feedforward hybrid actor
    - critic은 GRU 기반 intention critic
    - update는 rollout 전체 시퀀스를 한 번에 사용
      (flatten shuffle minibatch 아님)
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
        torch.save(self.critic.state_dict(), os.path.join(save_dir, "hybrid_intention_gru_critic.pt"))

    def load(self, load_dir: str):
        actor_path = os.path.join(load_dir, "hybrid_actor.pt")
        critic_path = os.path.join(load_dir, "hybrid_intention_gru_critic.pt")

        self.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
        self.critic.load_state_dict(torch.load(critic_path, map_location=self.device))

    @torch.no_grad()
    def act(
        self,
        obs_list: List[np.ndarray],
        critic_hidden_list: Optional[List[torch.Tensor]] = None,
        deterministic: bool = False,
    ):
        """
        step 단위 act

        입력:
          obs_list: [obs0, obs1, obs2], each shape (obs_dim_i,)
          critic_hidden_list: agent별 hidden

        반환:
          actions_np: List[np.ndarray]
          logps_np: List[float]
          values_np: List[float]
          new_critic_hidden_list: List[torch.Tensor]
        """
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")

        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]

        actions_t, logps_t = self.actor.act(obs_t_list, deterministic=deterministic)
        values_t, new_hidden_list = self.critic(
            obs_t_list,
            actions_t,
            hidden_list=critic_hidden_list,
            return_aux=False,
        )

        actions_np = [a.detach().cpu().numpy().astype(np.float32) for a in actions_t]
        logps_np = [float(lp.detach().cpu().item()) for lp in logps_t]
        values_np = [float(v.detach().cpu().item()) for v in values_t]

        new_hidden_list = [h.detach() for h in new_hidden_list]

        return actions_np, logps_np, values_np, new_hidden_list

    @torch.no_grad()
    def value(
        self,
        obs_list: List[np.ndarray],
        act_list: List[np.ndarray],
        critic_hidden_list: Optional[List[torch.Tensor]] = None,
    ):
        """
        step 단위 value
        """
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]
        act_t_list = [
            torch.as_tensor(act_i, dtype=torch.float32, device=self.device)
            for act_i in act_list
        ]

        values_t, new_hidden_list = self.critic(
            obs_t_list,
            act_t_list,
            hidden_list=critic_hidden_list,
            return_aux=False,
        )

        values_np = [float(v.detach().cpu().item()) for v in values_t]
        new_hidden_list = [h.detach() for h in new_hidden_list]
        return values_np, new_hidden_list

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

    def _flatten_seq_for_actor(self, x_list: List[torch.Tensor]) -> List[torch.Tensor]:
        flat_list = []
        for x in x_list:
            if x.dim() != 3:
                raise ValueError(f"Expected 3D tensor (B, T, D), got shape={tuple(x.shape)}")
            b, t, d = x.shape
            flat_list.append(x.reshape(b * t, d))
        return flat_list

    def _restore_seq_scalar(self, x_list: List[torch.Tensor], batch_size: int, seq_len: int) -> List[torch.Tensor]:
        restored = []
        for x in x_list:
            if x.dim() != 1:
                raise ValueError(f"Expected 1D tensor after actor eval, got shape={tuple(x.shape)}")
            restored.append(x.reshape(batch_size, seq_len))
        return restored
    def update(
        self,
        agent_rollouts: List[Dict[str, np.ndarray]],
        last_values: List[float],
        global_step: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        rollout dict keys:
          obs  : [T, obs_dim_i]
          act  : [T, act_dim_i]
          logp : [T]
          val  : [T]
          rew  : [T]
          done : [T]
        """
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

        T = None
        for i in range(self.num_agents):
            r = agent_rollouts[i]
            for k in ["obs", "act", "logp", "val", "rew", "done"]:
                if k not in r:
                    raise KeyError(f"agent_rollouts[{i}] missing key {k}")

            obs_i = r["obs"]
            act_i = r["act"]
            old_logp_i = r["logp"]
            val_i = r["val"]
            rew_i = r["rew"]
            done_i = r["done"]

            if T is None:
                T = obs_i.shape[0]
            elif obs_i.shape[0] != T:
                raise ValueError("All agent rollouts must share same horizon length")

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

        # (1, T, D) sequence batch
        obs_list_t = [
            torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device)
            for x in obs_list_np
        ]
        act_list_t = [
            torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device)
            for x in act_list_np
        ]
        old_logp_list_t = [
            torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device)
            for x in old_logp_list_np
        ]
        adv_list_t = [
            torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device)
            for x in adv_list_np
        ]
        ret_list_t = [
            torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device)
            for x in ret_list_np
        ]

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
            # actor logprob / entropy
            batch_size, seq_len = obs_list_t[0].shape[0], obs_list_t[0].shape[1]

            actor_obs_list_t = self._flatten_seq_for_actor(obs_list_t)  # [(B*T, D_i), ...]
            actor_act_list_t = self._flatten_seq_for_actor(act_list_t)  # [(B*T, A_i), ...]

            new_logp_list, entropy_list, mus, stds = self.actor.evaluate_actions(
                actor_obs_list_t,
                actor_act_list_t,
            )

            new_logp_list = self._restore_seq_scalar(new_logp_list, batch_size, seq_len)  # [(B, T), ...]
            entropy_list = self._restore_seq_scalar(entropy_list, batch_size, seq_len)  # [(B, T), ...]

            # critic values over whole sequence
            init_hidden = self.critic.init_hidden(batch_size=1, device=self.device)
            values_list, _ = self.critic(
                obs_list_t,
                act_list_t,
                hidden_list=init_hidden,
                return_aux=False,
            )

            for i in range(self.num_agents):
                if values_list[i].dim() == 1:
                    values_list[i] = values_list[i].unsqueeze(0)

            actor_losses = []
            critic_losses = []
            entropies_mean = []
            approx_kls = []
            clipfracs = []

            for i in range(self.num_agents):
                if not torch.isfinite(new_logp_list[i]).all():
                    raise ValueError(f"new_logp_list[{i}] became NaN/Inf")
                if not torch.isfinite(values_list[i]).all():
                    raise ValueError(f"values_list[{i}] became NaN/Inf")
                if not torch.isfinite(entropy_list[i]).all():
                    raise ValueError(f"entropy_list[{i}] became NaN/Inf")

                log_ratio_i = new_logp_list[i] - old_logp_list_t[i]
                if not torch.isfinite(log_ratio_i).all():
                    raise ValueError(f"log_ratio_i[{i}] became NaN/Inf")

                log_ratio_i = torch.clamp(log_ratio_i, -20.0, 20.0)
                ratio_i = torch.exp(log_ratio_i)

                surr1_i = ratio_i * adv_list_t[i]
                surr2_i = torch.clamp(
                    ratio_i,
                    1.0 - self.hp.clip_range,
                    1.0 + self.hp.clip_range,
                ) * adv_list_t[i]
                actor_loss_i = -torch.min(surr1_i, surr2_i).mean()

                critic_loss_i = ((values_list[i] - ret_list_t[i]) ** 2).mean()
                entropy_i = entropy_list[i].mean()

                with torch.no_grad():
                    approx_kl_i = (old_logp_list_t[i] - new_logp_list[i]).mean().item()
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