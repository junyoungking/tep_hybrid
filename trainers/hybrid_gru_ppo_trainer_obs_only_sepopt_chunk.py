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
    actor_lr: float = 5e-5
    critic_lr: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.1
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    n_epochs: int = 3
    batch_size: int = 0
    rollout_horizon: int = 512
    total_steps: int = 200_000
    log_every: int = 1000
    chunk_size: int = 128
    target_kl: Optional[float] = 0.01


class HybridGRUPPOObsOnlySepOptTrainer:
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

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=self.hp.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=self.hp.critic_lr)

    def save(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.actor.state_dict(), os.path.join(save_dir, "hybrid_actor.pt"))
        torch.save(self.critic.state_dict(), os.path.join(save_dir, "hybrid_intention_gru_obs_only_critic.pt"))

    @torch.no_grad()
    def act(
        self,
        obs_list: List[np.ndarray],
        critic_hidden_list: Optional[List[torch.Tensor]] = None,
        deterministic: bool = False,
    ):
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]

        actions_t, logps_t = self.actor.act(obs_t_list, deterministic=deterministic)
        values_t, new_hidden_list = self.critic(
            obs_t_list,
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
        critic_hidden_list: Optional[List[torch.Tensor]] = None,
    ):
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]

        values_t, new_hidden_list = self.critic(
            obs_t_list,
            hidden_list=critic_hidden_list,
            return_aux=False,
        )

        values_np = [float(v.detach().cpu().item()) for v in values_t]
        new_hidden_list = [h.detach() for h in new_hidden_list]
        return values_np, new_hidden_list

    def _compute_gae(self, rew: np.ndarray, val: np.ndarray, done: np.ndarray, last_value: float):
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

            # adv_mean_i = adv_i.mean()
            # adv_std_i = adv_i.std() + 1e-8
            # adv_i = (adv_i - adv_mean_i) / adv_std_i

            obs_list_np.append(obs_i)
            act_list_np.append(act_i)
            old_logp_list_np.append(old_logp_i)
            adv_list_np.append(adv_i)  # 정규화 전 raw adv 저장
            ret_list_np.append(ret_i)

            per_agent_adv_mean.append(float(adv_i.mean()))  # logging용은 raw로
            per_agent_adv_std.append(float(adv_i.std()))

        all_adv = np.concatenate(adv_list_np)  # 전체 에이전트 advantage 합치기
        global_mean = all_adv.mean()
        global_std = all_adv.std() + 1e-8
        adv_list_np = [(adv - global_mean) / global_std for adv in adv_list_np]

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
            early_stop = False

            for chunk_start in range(0, T, self.hp.chunk_size):
                chunk_end = min(chunk_start + self.hp.chunk_size, T)

                # ── chunk 슬라이싱 ──────────────────────────────
                # obs/act: (1, T, D) → (1, chunk, D)
                # logp/adv/ret: (1, T) → (1, chunk)
                c_obs = [x[:, chunk_start:chunk_end, :] for x in obs_list_t]
                c_act = [x[:, chunk_start:chunk_end, :] for x in act_list_t]
                c_logp = [x[:, chunk_start:chunk_end] for x in old_logp_list_t]
                c_adv = [x[:, chunk_start:chunk_end] for x in adv_list_t]
                c_ret = [x[:, chunk_start:chunk_end] for x in ret_list_t]

                chunk_len = chunk_end - chunk_start

                # ── actor forward ───────────────────────────────
                actor_obs_flat = self._flatten_seq_for_actor(c_obs)
                actor_act_flat = self._flatten_seq_for_actor(c_act)

                new_logp_list, entropy_list, _, _ = self.actor.evaluate_actions(
                    actor_obs_flat, actor_act_flat,
                )
                new_logp_list = self._restore_seq_scalar(new_logp_list, 1, chunk_len)
                entropy_list = self._restore_seq_scalar(entropy_list, 1, chunk_len)

                # ── critic forward (chunk마다 hidden zero reset) ─
                init_hidden = self.critic.init_hidden(batch_size=1, device=self.device)
                values_list, _ = self.critic(c_obs, hidden_list=init_hidden, return_aux=False)

                for i in range(self.num_agents):
                    if values_list[i].dim() == 1:
                        values_list[i] = values_list[i].unsqueeze(0)

                # ── critic update ───────────────────────────────
                critic_losses = []
                for i in range(self.num_agents):
                    critic_losses.append(((values_list[i] - c_ret[i]) ** 2).mean())
                critic_loss = torch.stack(critic_losses).mean()

                self.critic_opt.zero_grad(set_to_none=True)
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.hp.max_grad_norm)
                self.critic_opt.step()

                # ── actor update ────────────────────────────────
                actor_losses, entropies_mean, approx_kls, clipfracs = [], [], [], []

                for i in range(self.num_agents):
                    log_ratio_i = torch.clamp(new_logp_list[i] - c_logp[i], -20.0, 20.0)
                    ratio_i = torch.exp(log_ratio_i)

                    surr1_i = ratio_i * c_adv[i]
                    surr2_i = torch.clamp(ratio_i, 1 - self.hp.clip_range, 1 + self.hp.clip_range) * c_adv[i]
                    actor_losses.append(-torch.min(surr1_i, surr2_i).mean())
                    entropies_mean.append(entropy_list[i].mean())

                    with torch.no_grad():
                        approx_kls.append((c_logp[i] - new_logp_list[i]).mean().item())
                        clipfracs.append(((torch.abs(ratio_i - 1.0) > self.hp.clip_range).float().mean().item()))

                actor_loss = torch.stack(actor_losses).mean()
                entropy = torch.stack(entropies_mean).mean()
                actor_total_loss = actor_loss - self.hp.ent_coef * entropy

                self.actor_opt.zero_grad(set_to_none=True)
                actor_total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.hp.max_grad_norm)
                self.actor_opt.step()

                # ── logging ─────────────────────────────────────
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
                    early_stop = True
                    break

            if early_stop:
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