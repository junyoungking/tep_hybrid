import torch
import torch.nn as nn
from typing import List, Sequence, Tuple, Optional

from torch_geometric.nn import GATConv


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


class HybridIntentionNoGRUGATCritic(nn.Module):
    """
    -GRU ablation
    obs_i -> local preprocess_i -> GAT -> value

    주의:
    - GRU 없음
    - local_pre_out_dim == gat input dim 이 되도록 맞추는 게 좋음
    - 새 recurrent/MLP 추가 없음
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        local_pre_hidden_dims: Sequence[int] = (128,),
        local_pre_out_dim: int = 128,
        gat_hidden_dim: int = 128,
        gat_heads: int = 2,
        readout_hidden_dims: Sequence[int] = (128,),
        readout_dim: int = 128,
        local_value_hidden_dims: Sequence[int] = (64,),
        use_self_loops: bool = True,
        gat_dropout: float = 0.0,
    ):
        super().__init__()

        if len(obs_dims) != 3:
            raise ValueError(
                f"HybridIntentionNoGRUGATCritic expects exactly 3 agents, got obs_dims={len(obs_dims)}"
            )

        self.num_agents = 3
        self.obs_dims = list(obs_dims)
        self.local_pre_out_dim = int(local_pre_out_dim)
        self.gat_hidden_dim = int(gat_hidden_dim)
        self.gat_heads = int(gat_heads)
        self.readout_dim = int(readout_dim)
        self.use_self_loops = bool(use_self_loops)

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

        self.gat1 = GATConv(
            in_channels=self.local_pre_out_dim,
            out_channels=self.gat_hidden_dim,
            heads=1,
            concat=True,
            dropout=gat_dropout,
            add_self_loops=self.use_self_loops,
        )


        self.gat_activation = nn.ReLU()

        self.readout_net = build_mlp(
            input_dim=self.num_agents * self.gat_hidden_dim,
            hidden_dims=readout_hidden_dims,
            output_dim=self.readout_dim,
            activation=nn.ReLU,
        )
        init_linear_weights(self.readout_net)


        value_input_dim = self.gat_hidden_dim + self.readout_dim
        # local value heads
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

    def _infer_mode(self, x: torch.Tensor) -> str:
        if x.dim() == 1:
            return "single"
        elif x.dim() == 2:
            return "batch"
        elif x.dim() == 3:
            return "sequence"
        else:
            raise ValueError(f"Unsupported tensor shape: {tuple(x.shape)}")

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

    def _build_edge_index(self, device: torch.device) -> torch.Tensor:
        edges = []
        for src in range(self.num_agents):
            for dst in range(self.num_agents):
                if src == dst:
                    continue
                edges.append([src, dst])
        return torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()

    def _apply_gat(self, intentions: List[torch.Tensor]) -> List[torch.Tensor]:
        B, T, _ = intentions[0].shape
        device = intentions[0].device

        # (B, T, N, D) → (B*T*N, D) 로 한번에 flatten
        x = torch.stack(intentions, dim=2)                          # (B, T, N, D)
        x_flat = x.reshape(B * T * self.num_agents, -1)            # (B*T*N, D)

        # edge_index를 B*T개 그래프로 확장
        edge_index_single = self._build_edge_index(device)         # (2, E)
        edge_index = torch.cat([
            edge_index_single + i * self.num_agents
            for i in range(B * T)
        ], dim=1)                                                   # (2, E*B*T)

        # GAT 한 번에 처리
        h1 = self.gat1(x_flat, edge_index)                         # (B*T*N, gat_hidden)
        h1 = self.gat_activation(h1)

        # 원래 shape으로 복원
        h1 = h1.reshape(B, T, self.num_agents, self.gat_hidden_dim)  # (B, T, N, D')
        return [h1[:, :, i, :] for i in range(self.num_agents)]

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

        # GRU 없음: preprocess 출력이 곧 intention
        intentions = local_feats

        node_embeddings = self._apply_gat(intentions)

        joint_nodes = torch.cat(node_embeddings, dim=-1)
        joint_nodes_flat = joint_nodes.reshape(batch_size * seq_len, -1)
        readout_flat = self.readout_net(joint_nodes_flat)
        readout = readout_flat.reshape(batch_size, seq_len, self.readout_dim)

        values = []
        for i in range(self.num_agents):
            vi_input = torch.cat([node_embeddings[i], readout], dim=-1)
            vi_input_flat = vi_input.reshape(batch_size * seq_len, -1)

            v_body_flat = self.value_body(vi_input_flat)     # shared
            v_flat = self.value_head(v_body_flat).squeeze(-1)  # shared
            v_seq = v_flat.reshape(batch_size, seq_len)
            values.append(self._restore_value_shape(v_seq, mode))

        # hidden 없음. trainer 호환 위해 None list 반환
        new_hidden_list = [None] * self.num_agents

        if return_aux:
            aux = {
                "local_feats": local_feats,
                "intentions": intentions,
                "node_embeddings": node_embeddings,
                "joint_nodes": joint_nodes,
                "readout": readout,
            }
            return values, new_hidden_list, aux

        return values, new_hidden_list

    @torch.no_grad()
    def init_hidden(self, batch_size: int = 1, device=None, dtype=torch.float32):
        return [None] * self.num_agents

    @torch.no_grad()
    def reset_hidden_by_done(self, hidden_list, done):
        return [None] * self.num_agents