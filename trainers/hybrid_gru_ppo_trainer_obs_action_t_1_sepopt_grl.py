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
    # batch_size:
    #   0  → actor도 full-sequence (기존 동작)
    #   >0 → critic은 항상 full-sequence (GRU 때문에 필수),
    #         actor는 mini-batch shuffle 적용
    batch_size: int = 256
    rollout_horizon: int = 512
    total_steps: int = 200_000
    log_every: int = 1000
    target_kl: Optional[float] = 0.01
    # ── GRL type prediction loss 계수 (논문 Table IV: λ2 = 0.005) ──
    # 0.0으로 설정하면 GRL loss 비활성화 (GRL 없는 critic과 동일)
    lambda2: float = 0.005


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
        torch.save(self.critic.state_dict(), os.path.join(save_dir, "hybrid_intention_gru_grl_critic.pt"))

    # ──────────────────────────────────────────────────────────────
    # [수정 ①] act(): critic이 이제 (values, hiddens, loss_ce) 반환
    #           rollout 중에는 loss_ce 불필요 → _ 로 버림
    # ──────────────────────────────────────────────────────────────
    @torch.no_grad()
    def act(
        self,
        obs_list: List[np.ndarray],
        prev_act_list: List[np.ndarray],
        critic_hidden_list: Optional[List[torch.Tensor]] = None,
        deterministic: bool = False,
    ):
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]
        actions_t, logps_t = self.actor.act(obs_t_list, deterministic=deterministic)
        prev_act_t_list = [
            torch.as_tensor(a, dtype=torch.float32, device=self.device)
            for a in prev_act_list
        ]
        # [수정] values_t, new_hidden_list, _ (loss_ce 버림)
        values_t, new_hidden_list, _ = self.critic(
            obs_t_list,
            prev_act_t_list,
            hidden_list=critic_hidden_list,
            return_aux=False,
        )
        actions_np = [a.detach().cpu().numpy().astype(np.float32) for a in actions_t]
        logps_np   = [float(lp.detach().cpu().item()) for lp in logps_t]
        values_np  = [float(v.detach().cpu().item()) for v in values_t]
        new_hidden_list = [h.detach() for h in new_hidden_list]
        return actions_np, logps_np, values_np, new_hidden_list

    # ──────────────────────────────────────────────────────────────
    # [수정 ②] value(): 동일하게 언패킹 수정
    # ──────────────────────────────────────────────────────────────
    @torch.no_grad()
    def value(
        self,
        obs_list: List[np.ndarray],
        prev_act_list: List[np.ndarray],
        critic_hidden_list: Optional[List[torch.Tensor]] = None,
    ):
        obs_t_list = [
            torch.as_tensor(obs_i, dtype=torch.float32, device=self.device)
            for obs_i in obs_list
        ]
        prev_act_t_list = [
            torch.as_tensor(a, dtype=torch.float32, device=self.device)
            for a in prev_act_list
        ]
        # [수정] values_t, new_hidden_list, _ (loss_ce 버림)
        values_t, new_hidden_list, _ = self.critic(
            obs_t_list,
            prev_act_t_list,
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
        return adv, adv + val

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

        # ── GAE 계산 ─────────────────────────────────────────────────
        obs_list_np, act_list_np, prev_act_list_np = [], [], []
        old_logp_list_np, adv_list_np, ret_list_np = [], [], []
        per_agent_adv_mean, per_agent_adv_std = [], []
        T = None

        for i in range(self.num_agents):
            r = agent_rollouts[i]
            obs_i, act_i, prev_act_i = r["obs"], r["act"], r["prev_act"]
            old_logp_i, val_i, rew_i, done_i = r["logp"], r["val"], r["rew"], r["done"]

            if T is None:
                T = obs_i.shape[0]
            elif obs_i.shape[0] != T:
                raise ValueError("All agent rollouts must share same horizon length")

            adv_i, ret_i = self._compute_gae(
                rew=rew_i, val=val_i, done=done_i, last_value=float(last_values[i])
            )

            obs_list_np.append(obs_i)
            act_list_np.append(act_i)
            prev_act_list_np.append(prev_act_i)
            old_logp_list_np.append(old_logp_i)
            adv_list_np.append(adv_i)
            ret_list_np.append(ret_i)
            per_agent_adv_mean.append(float(adv_i.mean()))
            per_agent_adv_std.append(float(adv_i.std()))

        # joint advantage normalization
        all_adv  = np.concatenate(adv_list_np)
        g_mean   = all_adv.mean()
        g_std    = all_adv.std() + 1e-8
        adv_list_np = [(adv - g_mean) / g_std for adv in adv_list_np]

        use_actor_minibatch = self.hp.batch_size > 0

        # ── full-sequence tensor (critic용, 항상 필요) ────────────────
        obs_list_seq      = [torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device) for x in obs_list_np]
        prev_act_list_seq = [torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device) for x in prev_act_list_np]
        ret_list_seq      = [torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device) for x in ret_list_np]

        # ── flat tensor (actor mini-batch용) ─────────────────────────
        if use_actor_minibatch:
            obs_list_flat      = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in obs_list_np]
            act_list_flat      = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in act_list_np]
            old_logp_list_flat = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in old_logp_list_np]
            adv_list_flat      = [torch.as_tensor(x, dtype=torch.float32, device=self.device) for x in adv_list_np]
        else:
            act_list_seq      = [torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device) for x in act_list_np]
            old_logp_list_seq = [torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device) for x in old_logp_list_np]
            adv_list_seq      = [torch.as_tensor(x[None, ...], dtype=torch.float32, device=self.device) for x in adv_list_np]

        # ── logging accumulators ──────────────────────────────────────
        actor_loss_sum   = 0.0
        critic_loss_sum  = 0.0  # TD loss only (wandb 비교용)
        ce_loss_sum      = 0.0  # type prediction CE loss
        total_critic_sum = 0.0  # TD + lambda2*CE (실제 backward용)
        entropy_sum      = 0.0
        approx_kl_sum    = 0.0
        clipfrac_sum     = 0.0
        actor_update_count  = 0
        critic_update_count = 0

        per_agent_actor_loss_sum  = [0.0] * self.num_agents
        per_agent_critic_loss_sum = [0.0] * self.num_agents
        per_agent_entropy_sum     = [0.0] * self.num_agents
        per_agent_kl_sum          = [0.0] * self.num_agents
        per_agent_clipfrac_sum    = [0.0] * self.num_agents
        per_agent_adv_std_sum     = [0.0] * self.num_agents
        per_agent_ratio_std_sum   = [0.0] * self.num_agents

        batch_size_seq = obs_list_seq[0].shape[0]  # 항상 1
        seq_len        = obs_list_seq[0].shape[1]  # T

        # ══════════════════════════════════════════════════════════════
        # Critic loop — 항상 full-sequence, n_epochs 전부 (early stop 없음)
        # ══════════════════════════════════════════════════════════════
        for _ in range(self.hp.n_epochs):
            init_hidden = self.critic.init_hidden(batch_size=1, device=self.device)

            # [수정 ③] critic이 (values, hiddens, loss_ce) 반환
            values_list, _, loss_ce = self.critic(
                obs_list_seq,
                prev_act_list=prev_act_list_seq,
                hidden_list=init_hidden,
                return_aux=False,
            )

            for i in range(self.num_agents):
                if values_list[i].dim() == 1:
                    values_list[i] = values_list[i].unsqueeze(0)

            # TD loss
            critic_losses = [
                ((values_list[i] - ret_list_seq[i]) ** 2).mean()
                for i in range(self.num_agents)
            ]
            td_loss = torch.stack(critic_losses).mean()

            # [수정 ④] total critic loss = TD + λ2 * CE
            total_critic_loss = td_loss + self.hp.lambda2 * loss_ce

            self.critic_opt.zero_grad(set_to_none=True)
            total_critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.hp.max_grad_norm)
            self.critic_opt.step()

            critic_loss_sum  += float(td_loss.item())
            ce_loss_sum      += float(loss_ce.item())
            total_critic_sum += float(total_critic_loss.item())
            critic_update_count += 1

            for i in range(self.num_agents):
                per_agent_critic_loss_sum[i] += float(critic_losses[i].item())

        # ══════════════════════════════════════════════════════════════
        # Actor loop — batch_size > 0이면 mini-batch, 아니면 full-seq
        # ══════════════════════════════════════════════════════════════
        if use_actor_minibatch:
            inds = np.arange(T)
            for _ in range(self.hp.n_epochs):
                np.random.shuffle(inds)
                early_stop = False

                for start in range(0, T, self.hp.batch_size):
                    mb_idx  = inds[start:start + self.hp.batch_size]
                    mb_obs  = [x[mb_idx] for x in obs_list_flat]
                    mb_act  = [x[mb_idx] for x in act_list_flat]
                    mb_logp = [x[mb_idx] for x in old_logp_list_flat]
                    mb_adv  = [x[mb_idx] for x in adv_list_flat]

                    new_logp_list, entropy_list, _, _ = self.actor.evaluate_actions(mb_obs, mb_act)

                    actor_losses, entropies_mean, approx_kls, clipfracs = [], [], [], []
                    for i in range(self.num_agents):
                        log_ratio_i = torch.clamp(new_logp_list[i] - mb_logp[i], -20.0, 20.0)
                        ratio_i = torch.exp(log_ratio_i)
                        surr1_i = ratio_i * mb_adv[i]
                        surr2_i = torch.clamp(ratio_i, 1 - self.hp.clip_range,
                                              1 + self.hp.clip_range) * mb_adv[i]
                        actor_losses.append(-torch.min(surr1_i, surr2_i).mean())
                        entropies_mean.append(entropy_list[i].mean())
                        with torch.no_grad():
                            approx_kls.append((mb_logp[i] - new_logp_list[i]).mean().item())
                            clipfracs.append((torch.abs(ratio_i - 1.0) > self.hp.clip_range)
                                             .float().mean().item())

                    actor_loss = torch.stack(actor_losses).mean()
                    entropy    = torch.stack(entropies_mean).mean()
                    actor_total_loss = actor_loss - self.hp.ent_coef * entropy
                    self.actor_opt.zero_grad(set_to_none=True)
                    actor_total_loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), self.hp.max_grad_norm)
                    self.actor_opt.step()

                    actor_loss_sum  += float(actor_loss.item())
                    entropy_sum     += float(entropy.item())
                    approx_kl_sum   += float(np.mean(approx_kls))
                    clipfrac_sum    += float(np.mean(clipfracs))
                    actor_update_count += 1

                    for i in range(self.num_agents):
                        per_agent_actor_loss_sum[i] += float(actor_losses[i].item())
                        per_agent_entropy_sum[i]    += float(entropies_mean[i].item())
                        per_agent_kl_sum[i]         += float(approx_kls[i])
                        per_agent_clipfrac_sum[i]   += float(clipfracs[i])
                        per_agent_adv_std_sum[i]    += float(mb_adv[i].std().item())
                        with torch.no_grad():
                            per_agent_ratio_std_sum[i] += float(
                                torch.exp(torch.clamp(new_logp_list[i] - mb_logp[i],
                                                      -20.0, 20.0)).std().item())

                    if self.hp.target_kl is not None and any(kl > self.hp.target_kl for kl in approx_kls):
                        early_stop = True
                        break

                if early_stop:
                    break

        else:
            actor_obs_flat  = self._flatten_seq_for_actor(obs_list_seq)
            actor_act_flat  = self._flatten_seq_for_actor(act_list_seq)
            # logp/adv는 scalar per step → (1, T) 2D이므로 reshape(-1)으로 1D 변환
            actor_logp_flat = [x.reshape(-1) for x in old_logp_list_seq]
            actor_adv_flat  = [x.reshape(-1) for x in adv_list_seq]

            for _ in range(self.hp.n_epochs):
                new_logp_list, entropy_list, _, _ = self.actor.evaluate_actions(
                    actor_obs_flat, actor_act_flat,
                )
                new_logp_list_r = self._restore_seq_scalar(new_logp_list, batch_size_seq, seq_len)
                entropy_list_r  = self._restore_seq_scalar(entropy_list,  batch_size_seq, seq_len)
                actor_logp_seq  = self._restore_seq_scalar(actor_logp_flat, batch_size_seq, seq_len)
                actor_adv_seq   = self._restore_seq_scalar(actor_adv_flat,  batch_size_seq, seq_len)

                actor_losses, entropies_mean, approx_kls, clipfracs = [], [], [], []
                for i in range(self.num_agents):
                    log_ratio_i = torch.clamp(new_logp_list_r[i] - actor_logp_seq[i], -20.0, 20.0)
                    ratio_i = torch.exp(log_ratio_i)
                    surr1_i = ratio_i * actor_adv_seq[i]
                    surr2_i = torch.clamp(ratio_i, 1 - self.hp.clip_range,
                                          1 + self.hp.clip_range) * actor_adv_seq[i]
                    actor_losses.append(-torch.min(surr1_i, surr2_i).mean())
                    entropies_mean.append(entropy_list_r[i].mean())
                    with torch.no_grad():
                        approx_kls.append((actor_logp_seq[i] - new_logp_list_r[i]).mean().item())
                        clipfracs.append((torch.abs(ratio_i - 1.0) > self.hp.clip_range)
                                         .float().mean().item())

                actor_loss = torch.stack(actor_losses).mean()
                entropy    = torch.stack(entropies_mean).mean()
                actor_total_loss = actor_loss - self.hp.ent_coef * entropy
                self.actor_opt.zero_grad(set_to_none=True)
                actor_total_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.hp.max_grad_norm)
                self.actor_opt.step()

                actor_loss_sum  += float(actor_loss.item())
                entropy_sum     += float(entropy.item())
                approx_kl_sum   += float(np.mean(approx_kls))
                clipfrac_sum    += float(np.mean(clipfracs))
                actor_update_count += 1

                for i in range(self.num_agents):
                    per_agent_actor_loss_sum[i] += float(actor_losses[i].item())
                    per_agent_entropy_sum[i]    += float(entropies_mean[i].item())
                    per_agent_kl_sum[i]         += float(approx_kls[i])
                    per_agent_clipfrac_sum[i]   += float(clipfracs[i])
                    per_agent_adv_std_sum[i]    += float(actor_adv_seq[i].std().item())
                    with torch.no_grad():
                        per_agent_ratio_std_sum[i] += float(
                            torch.exp(torch.clamp(new_logp_list_r[i] - actor_logp_seq[i],
                                                  -20.0, 20.0)).std().item())

                if self.hp.target_kl is not None and any(kl > self.hp.target_kl for kl in approx_kls):
                    break

        # ── logs ──────────────────────────────────────────────────────
        na = max(actor_update_count, 1)
        nc = max(critic_update_count, 1)

        logs = {
            "loss/actor":        actor_loss_sum   / na,
            "loss/critic_td":    critic_loss_sum  / nc,   # TD loss만
            "loss/critic_ce":    ce_loss_sum      / nc,   # type prediction CE
            "loss/critic_total": total_critic_sum / nc,   # TD + λ2*CE
            "loss/entropy":      entropy_sum      / na,
            "train/approx_kl":   approx_kl_sum   / na,
            "train/clipfrac":    clipfrac_sum     / na,
        }

        for i in range(self.num_agents):
            logs[f"agent_{i}/loss_actor"]     = per_agent_actor_loss_sum[i]  / na
            logs[f"agent_{i}/loss_critic"]    = per_agent_critic_loss_sum[i] / nc
            logs[f"agent_{i}/entropy"]        = per_agent_entropy_sum[i]     / na
            logs[f"agent_{i}/approx_kl"]      = per_agent_kl_sum[i]         / na
            logs[f"agent_{i}/clipfrac"]       = per_agent_clipfrac_sum[i]    / na
            logs[f"agent_{i}/adv_mean_raw"]   = per_agent_adv_mean[i]
            logs[f"agent_{i}/adv_std_raw"]    = per_agent_adv_std[i]
            logs[f"agent_{i}/adv_std_normed"] = per_agent_adv_std_sum[i]    / na
            logs[f"agent_{i}/ratio_std"]      = per_agent_ratio_std_sum[i]  / na

        if self.writer is not None and global_step is not None:
            for k, v in logs.items():
                self.writer.add_scalar(k, v, global_step)

        return logs