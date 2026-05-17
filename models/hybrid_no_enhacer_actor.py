import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import List, Sequence, Tuple


def build_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    activation=nn.ReLU,
    output_activation=None,
) -> nn.Sequential:
    layers = []
    prev_dim = input_dim

    for h in hidden_dims:
        layers.append(nn.Linear(prev_dim, h))
        layers.append(activation())
        prev_dim = h

    layers.append(nn.Linear(prev_dim, output_dim))

    if output_activation is not None:
        layers.append(output_activation())

    return nn.Sequential(*layers)


def init_linear_weights(module: nn.Module, final_gain: float = 1.0):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.constant_(m.bias, 0.0)

    # 마지막 Linear gain을 따로 조정하고 싶으면 바깥에서 head에 별도 적용
    return module


class HybridActor(nn.Module):
    """
    3-agent hybrid actor

    구조:
      local obs_processing_i
        -> shared obs_enhancer
        -> local action_head_i
        -> mu_i, std_i

    입력:
      obs_list = [obs_0, obs_1, obs_2]
      각 obs_i shape:
        - (obs_dim_i,) 또는
        - (batch, obs_dim_i)

    출력:
      mus, stds
      각 원소 shape:
        - (act_dim_i,) 또는
        - (batch, act_dim_i)
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        act_dims: Sequence[int],
        local_obs_hidden_dims: Sequence[int] = (128,),
        local_obs_out_dim: int = 128,
        shared_obs_hidden_dims: Sequence[int] = (128,),
        shared_obs_out_dim: int = 128,
        local_action_hidden_dims: Sequence[int] = (128,),
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()

        if len(obs_dims) != 3 or len(act_dims) != 3:
            raise ValueError(
                f"HybridActor expects exactly 3 agents, got obs_dims={len(obs_dims)}, act_dims={len(act_dims)}"
            )

        self.num_agents = 3
        self.obs_dims = list(obs_dims)
        self.act_dims = list(act_dims)
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        # ----------------------------------------
        # local obs_processing
        # ----------------------------------------
        self.obs_processing = nn.ModuleList()
        for obs_dim in self.obs_dims:
            net = build_mlp(
                input_dim=obs_dim,
                hidden_dims=local_obs_hidden_dims,
                output_dim=local_obs_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(net)
            self.obs_processing.append(net)

        # ----------------------------------------
        # shared obs_enhanced
        # ----------------------------------------
        # self.obs_enhancer = build_mlp(
        #     input_dim=local_obs_out_dim,
        #     hidden_dims=shared_obs_hidden_dims,
        #     output_dim=shared_obs_out_dim,
        #     activation=nn.ReLU,
        # )
        # init_linear_weights(self.obs_enhancer)

        # ----------------------------------------
        # local action heads
        # ----------------------------------------
        self.action_bodies = nn.ModuleList()
        self.mu_heads = nn.ModuleList()
        self.log_std_params = nn.ParameterList()

        for act_dim in self.act_dims:
            body = build_mlp(
                input_dim=shared_obs_out_dim,
                hidden_dims=local_action_hidden_dims,
                output_dim=local_action_hidden_dims[-1] if len(local_action_hidden_dims) > 0 else shared_obs_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(body)

            body_out_dim = (
                local_action_hidden_dims[-1]
                if len(local_action_hidden_dims) > 0
                else shared_obs_out_dim
            )

            mu_head = nn.Linear(body_out_dim, act_dim)
            nn.init.orthogonal_(mu_head.weight, gain=0.01)
            nn.init.constant_(mu_head.bias, 0.0)

            log_std = nn.Parameter(torch.zeros(act_dim))

            self.action_bodies.append(body)
            self.mu_heads.append(mu_head)
            self.log_std_params.append(log_std)

    def _ensure_batch(self, x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        if x.dim() == 1:
            return x.unsqueeze(0), True
        if x.dim() == 2:
            return x, False
        raise ValueError(f"Expected 1D or 2D tensor, got shape={tuple(x.shape)}")

    def _split_input_check(self, obs_list: List[torch.Tensor]):
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")

    def forward(self, obs_list: List[torch.Tensor]):
        self._split_input_check(obs_list)

        mus = []
        stds = []

        for i in range(self.num_agents):
            obs_i, squeeze_back = self._ensure_batch(obs_list[i])

            h_local = self.obs_processing[i](obs_i)
            # h_shared = self.obs_enhancer(h_local)
            h_action = self.action_bodies[i](h_local)

            mu_i = self.mu_heads[i](h_action)

            log_std_i = self.log_std_params[i].unsqueeze(0).expand_as(mu_i)
            log_std_i = torch.clamp(log_std_i, self.log_std_min, self.log_std_max)
            std_i = torch.exp(log_std_i)

            if squeeze_back:
                mu_i = mu_i.squeeze(0)
                std_i = std_i.squeeze(0)

            mus.append(mu_i)
            stds.append(std_i)

        return mus, stds

    def get_distributions(self, obs_list: List[torch.Tensor]):
        mus, stds = self.forward(obs_list)
        dists = [Normal(mu_i, std_i) for mu_i, std_i in zip(mus, stds)]
        return dists

    @torch.no_grad()
    def act(self, obs_list: List[torch.Tensor], deterministic: bool = False):
        """
        반환:
          actions: List[Tensor]
          logps:   List[Tensor]  (agent별 scalar)
        """
        dists = self.get_distributions(obs_list)

        actions = []
        logps = []

        for dist in dists:
            if deterministic:
                a = dist.mean
            else:
                a = dist.sample()

            a = torch.clamp(a, -1.0, 1.0)
            logp = dist.log_prob(a).sum(dim=-1)

            actions.append(a)
            logps.append(logp)

        return actions, logps

    def evaluate_actions(self, obs_list: List[torch.Tensor], action_list: List[torch.Tensor]):
        """
        PPO update용

        반환:
          new_logps: List[Tensor]   # shape: (batch,)
          entropies: List[Tensor]   # shape: (batch,)
          mus: List[Tensor]
          stds: List[Tensor]
        """
        if len(action_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(action_list)}")

        dists = self.get_distributions(obs_list)

        new_logps = []
        entropies = []
        mus = []
        stds = []

        for i, dist in enumerate(dists):
            act_i, _ = self._ensure_batch(action_list[i])
            logp_i = dist.log_prob(act_i).sum(dim=-1)
            ent_i = dist.entropy().sum(dim=-1)

            new_logps.append(logp_i)
            entropies.append(ent_i)
            mus.append(dist.mean)
            stds.append(dist.stddev)

        return new_logps, entropies, mus, stds