import torch
import torch.nn as nn
from typing import List, Sequence, Tuple, Optional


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


def init_linear_weights(module: nn.Module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
            nn.init.constant_(m.bias, 0.0)
    return module


class HybridIntentionNoGRUNoGATCritic(nn.Module):
    """
    obs-only no-GRU + no-GAT critic

    구조:
    - obs_i -> local_pre
    - 각 agent embedding을 단순 concat
    - global readout 생성
    - 각 agent는 [local_embed_i, global_readout]으로 value 예측

    기존 실험과 비교를 위해
    - local_pre / readout / value head 크기는 최대한 기존과 동일하게 유지
    - hidden state는 사용하지 않으므로 None 기반 인터페이스 유지
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        local_pre_hidden_dims: Sequence[int] = (128,),
        local_pre_out_dim: int = 128,
        readout_hidden_dims: Sequence[int] = (128,),
        readout_dim: int = 128,
        local_value_hidden_dims: Sequence[int] = (64,),
    ):
        super().__init__()

        if len(obs_dims) != 3:
            raise ValueError(
                f"HybridIntentionNoGRUNoGATCritic expects exactly 3 agents, got obs_dims={len(obs_dims)}"
            )

        self.num_agents = 3
        self.obs_dims = list(obs_dims)
        self.local_pre_out_dim = int(local_pre_out_dim)
        self.readout_dim = int(readout_dim)

        # local preprocessors
        self.local_preprocessors = nn.ModuleList()
        for obs_dim in self.obs_dims:
            net = build_mlp(
                input_dim=obs_dim,
                hidden_dims=local_pre_hidden_dims,
                output_dim=self.local_pre_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(net)
            self.local_preprocessors.append(net)

        # global readout from concatenated local embeddings
        self.readout_net = build_mlp(
            input_dim=self.num_agents * self.local_pre_out_dim,
            hidden_dims=readout_hidden_dims,
            output_dim=self.readout_dim,
            activation=nn.ReLU,
        )
        init_linear_weights(self.readout_net)
        value_input_dim = self.local_pre_out_dim + self.readout_dim
        # shared value body / shared value head
        if len(local_value_hidden_dims) > 0:
            self.value_body = build_mlp(
                input_dim=value_input_dim,
                hidden_dims=local_value_hidden_dims[:-1],
                output_dim=local_value_hidden_dims[-1],
                activation=nn.ReLU,
            )
            init_linear_weights(self.value_body)
            body_out_dim = local_value_hidden_dims[-1]
        else:
            self.value_body = nn.Identity()
            body_out_dim = value_input_dim

        self.value_head = nn.Linear(body_out_dim, 1)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.constant_(self.value_head.bias, 0.0)

    def _to_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, str]:
        if x.dim() == 1:
            return x.unsqueeze(0).unsqueeze(0), "single"
        if x.dim() == 2:
            return x.unsqueeze(1), "batch"
        if x.dim() == 3:
            return x, "sequence"
        raise ValueError(f"Unsupported tensor shape: {tuple(x.shape)}")

    def _restore_value_shape(self, value_seq: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "single":
            return value_seq.squeeze(0).squeeze(0)
        if mode == "batch":
            return value_seq.squeeze(1)
        if mode == "sequence":
            return value_seq
        raise ValueError(f"Unknown mode: {mode}")

    def forward(
        self,
        obs_list: List[torch.Tensor],
        hidden_list: Optional[List[Optional[torch.Tensor]]] = None,
        return_aux: bool = False,
    ):
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")

        seq_inputs = []
        modes = []
        batch_sizes = []
        seq_lens = []

        for i in range(self.num_agents):
            obs_seq, mode_obs = self._to_sequence(obs_list[i])
            seq_inputs.append(obs_seq)
            modes.append(mode_obs)
            batch_sizes.append(obs_seq.shape[0])
            seq_lens.append(obs_seq.shape[1])

        if len(set(modes)) != 1:
            raise ValueError(f"All agents must share same input mode, got {modes}")
        if len(set(batch_sizes)) != 1:
            raise ValueError(f"All agents must share same batch size, got {batch_sizes}")
        if len(set(seq_lens)) != 1:
            raise ValueError(f"All agents must share same sequence length, got {seq_lens}")

        mode = modes[0]
        batch_size = batch_sizes[0]
        seq_len = seq_lens[0]

        local_feats = []
        for i in range(self.num_agents):
            x_i = seq_inputs[i]
            x_i_flat = x_i.reshape(batch_size * seq_len, -1)
            p_i_flat = self.local_preprocessors[i](x_i_flat)
            p_i = p_i_flat.reshape(batch_size, seq_len, self.local_pre_out_dim)
            local_feats.append(p_i)

        joint_nodes = torch.cat(local_feats, dim=-1)  # (B, T, 3*local_pre_out_dim)
        joint_nodes_flat = joint_nodes.reshape(batch_size * seq_len, -1)
        readout_flat = self.readout_net(joint_nodes_flat)
        readout = readout_flat.reshape(batch_size, seq_len, self.readout_dim)

        values = []
        for i in range(self.num_agents):
            vi_input = torch.cat([local_feats[i], readout], dim=-1)
            vi_input_flat = vi_input.reshape(batch_size * seq_len, -1)

            v_body_flat = self.value_body(vi_input_flat)     # shared
            v_flat = self.value_head(v_body_flat).squeeze(-1)  # shared
            v_seq = v_flat.reshape(batch_size, seq_len)

            v_restored = self._restore_value_shape(v_seq, mode)
            values.append(v_restored)

        new_hidden_list = [None] * self.num_agents

        if return_aux:
            aux = {
                "local_feats": local_feats,
                "joint_nodes": joint_nodes,
                "readout": readout,
            }
            return values, new_hidden_list, aux

        return values, new_hidden_list

    @torch.no_grad()
    def init_hidden(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> List[Optional[torch.Tensor]]:
        return [None for _ in range(self.num_agents)]

    @torch.no_grad()
    def reset_hidden_by_done(
        self,
        hidden_list: List[Optional[torch.Tensor]],
        done: torch.Tensor,
    ) -> List[Optional[torch.Tensor]]:
        return [None for _ in range(self.num_agents)]