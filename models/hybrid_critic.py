import torch
import torch.nn as nn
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
    return module


class HybridCritic(nn.Module):
    """
    3-agent hybrid critic

    구조:
      local obs/action preprocessing_i
        -> shared intention
        -> intentions concat
        -> shared intention_agg
        -> shared critic trunk
        -> local value head_i

    입력:
      obs_list = [obs_0, obs_1, obs_2]
      act_list = [act_0, act_1, act_2]

      각 obs_i shape:
        - (obs_dim_i,) 또는
        - (batch, obs_dim_i)

      각 act_i shape:
        - (act_dim_i,) 또는
        - (batch, act_dim_i)

    출력:
      values = [v_0, v_1, v_2]
      각 value shape:
        - scalar 또는
        - (batch,)
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        act_dims: Sequence[int],
        local_pre_hidden_dims: Sequence[int] = (128,),
        local_pre_out_dim: int = 128,
        shared_intention_hidden_dims: Sequence[int] = (128,),
        intention_dim: int = 128,
        shared_agg_hidden_dims: Sequence[int] = (128,),
        agg_out_dim: int = 128,
        shared_critic_hidden_dims: Sequence[int] = (128,),
        shared_critic_out_dim: int = 128,
        local_value_hidden_dims: Sequence[int] = (64,),
    ):
        super().__init__()

        if len(obs_dims) != 3 or len(act_dims) != 3:
            raise ValueError(
                f"HybridCritic expects exactly 3 agents, got obs_dims={len(obs_dims)}, act_dims={len(act_dims)}"
            )

        self.num_agents = 3
        self.obs_dims = list(obs_dims)
        self.act_dims = list(act_dims)

        # ----------------------------------------
        # local obs/action preprocessing
        # ----------------------------------------
        self.obs_action_processing = nn.ModuleList()
        for obs_dim, act_dim in zip(self.obs_dims, self.act_dims):
            net = build_mlp(
                input_dim=obs_dim + act_dim,
                hidden_dims=local_pre_hidden_dims,
                output_dim=local_pre_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(net)
            self.obs_action_processing.append(net)

        # ----------------------------------------
        # shared intention
        # ----------------------------------------
        self.intention = build_mlp(
            input_dim=local_pre_out_dim,
            hidden_dims=shared_intention_hidden_dims,
            output_dim=intention_dim,
            activation=nn.ReLU,
        )
        init_linear_weights(self.intention)

        # ----------------------------------------
        # shared intention aggregation
        # concat 3 intentions -> agg embedding
        # ----------------------------------------
        self.intention_agg = build_mlp(
            input_dim=self.num_agents * intention_dim,
            hidden_dims=shared_agg_hidden_dims,
            output_dim=agg_out_dim,
            activation=nn.ReLU,
        )
        init_linear_weights(self.intention_agg)

        # ----------------------------------------
        # shared critic trunk
        # ----------------------------------------
        self.critic_shared = build_mlp(
            input_dim=agg_out_dim,
            hidden_dims=shared_critic_hidden_dims,
            output_dim=shared_critic_out_dim,
            activation=nn.ReLU,
        )
        init_linear_weights(self.critic_shared)

        # ----------------------------------------
        # local value heads
        # ----------------------------------------
        self.value_bodies = nn.ModuleList()
        self.value_heads = nn.ModuleList()

        for _ in range(self.num_agents):
            body = build_mlp(
                input_dim=shared_critic_out_dim,
                hidden_dims=local_value_hidden_dims,
                output_dim=local_value_hidden_dims[-1] if len(local_value_hidden_dims) > 0 else shared_critic_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(body)

            body_out_dim = (
                local_value_hidden_dims[-1]
                if len(local_value_hidden_dims) > 0
                else shared_critic_out_dim
            )

            head = nn.Linear(body_out_dim, 1)
            nn.init.orthogonal_(head.weight, gain=1.0)
            nn.init.constant_(head.bias, 0.0)

            self.value_bodies.append(body)
            self.value_heads.append(head)

    def _ensure_batch(self, x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        if x.dim() == 1:
            return x.unsqueeze(0), True
        if x.dim() == 2:
            return x, False
        raise ValueError(f"Expected 1D or 2D tensor, got shape={tuple(x.shape)}")

    def _input_check(self, obs_list: List[torch.Tensor], act_list: List[torch.Tensor]):
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")
        if len(act_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(act_list)}")

    def forward(
        self,
        obs_list: List[torch.Tensor],
        act_list: List[torch.Tensor],
        return_aux: bool = False,
    ):
        self._input_check(obs_list, act_list)

        local_feats = []
        intentions = []
        squeeze_flags = []

        # ----------------------------------------
        # local preprocess -> shared intention
        # ----------------------------------------
        for i in range(self.num_agents):
            obs_i, squeeze_obs = self._ensure_batch(obs_list[i])
            act_i, squeeze_act = self._ensure_batch(act_list[i])

            if squeeze_obs != squeeze_act:
                raise ValueError(
                    f"obs/action batch mismatch for agent {i}: obs shape={tuple(obs_i.shape)}, act shape={tuple(act_i.shape)}"
                )

            squeeze_flags.append(squeeze_obs)

            x_i = torch.cat([obs_i, act_i], dim=-1)
            local_i = self.obs_action_processing[i](x_i)
            intention_i = self.intention(local_i)

            local_feats.append(local_i)
            intentions.append(intention_i)

        # ----------------------------------------
        # shared aggregation
        # ----------------------------------------
        joint_intention = torch.cat(intentions, dim=-1)
        agg_feat = self.intention_agg(joint_intention)
        critic_feat = self.critic_shared(agg_feat)

        # ----------------------------------------
        # local value heads
        # ----------------------------------------
        values = []
        for i in range(self.num_agents):
            v_body = self.value_bodies[i](critic_feat)
            v_i = self.value_heads[i](v_body).squeeze(-1)

            if squeeze_flags[i]:
                v_i = v_i.squeeze(0)

            values.append(v_i)

        if return_aux:
            aux = {
                "local_feats": local_feats,
                "intentions": intentions,
                "joint_intention": joint_intention,
                "agg_feat": agg_feat,
                "critic_feat": critic_feat,
            }
            return values, aux

        return values