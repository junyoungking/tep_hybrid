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


class HybridIntentionGRUGATActionEncoderCritic(nn.Module):
    """
    obs + action encoder hybrid GRU + GAT critic

    구조:
    obs_i  -> local_obs_encoder_i   --\
                                       -> local_fuse_i -> shared GRU -> GAT -> readout -> value
    act_i  -> local_action_encoder_i --/
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        act_dims: Sequence[int],
        local_obs_hidden_dims: Sequence[int] = (128,),
        local_obs_out_dim: int = 128,
        local_action_hidden_dims: Sequence[int] = (64,),
        local_action_out_dim: int = 64,
        local_fuse_hidden_dims: Sequence[int] = (128,),
        local_fuse_out_dim: int = 128,
        gru_hidden_dim: int = 128,
        gru_num_layers: int = 1,
        gat_hidden_dim: int = 128,
        gat_heads: int = 2,
        readout_hidden_dims: Sequence[int] = (128,),
        readout_dim: int = 128,
        local_value_hidden_dims: Sequence[int] = (64,),
        use_self_loops: bool = True,
        gat_dropout: float = 0.0,
    ):
        super().__init__()

        if len(obs_dims) != 3 or len(act_dims) != 3:
            raise ValueError(
                f"HybridIntentionGRUGATActionEncoderCritic expects exactly 3 agents, "
                f"got obs_dims={len(obs_dims)}, act_dims={len(act_dims)}"
            )

        self.num_agents = 3
        self.obs_dims = list(obs_dims)
        self.act_dims = list(act_dims)

        self.local_obs_out_dim = int(local_obs_out_dim)
        self.local_action_out_dim = int(local_action_out_dim)
        self.local_fuse_out_dim = int(local_fuse_out_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.gru_num_layers = int(gru_num_layers)
        self.gat_hidden_dim = int(gat_hidden_dim)
        self.gat_heads = int(gat_heads)
        self.readout_dim = int(readout_dim)
        self.use_self_loops = bool(use_self_loops)

        # local obs encoders
        self.local_obs_encoders = nn.ModuleList()
        for obs_dim in self.obs_dims:
            net = build_mlp(
                input_dim=obs_dim,
                hidden_dims=local_obs_hidden_dims,
                output_dim=self.local_obs_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(net)
            self.local_obs_encoders.append(net)

        # local action encoders
        self.local_action_encoders = nn.ModuleList()
        for act_dim in self.act_dims:
            net = build_mlp(
                input_dim=act_dim,
                hidden_dims=local_action_hidden_dims,
                output_dim=self.local_action_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(net)
            self.local_action_encoders.append(net)

        # local fuse nets
        self.local_fuse_nets = nn.ModuleList()
        for _ in range(self.num_agents):
            net = build_mlp(
                input_dim=self.local_obs_out_dim + self.local_action_out_dim,
                hidden_dims=local_fuse_hidden_dims,
                output_dim=self.local_fuse_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(net)
            self.local_fuse_nets.append(net)

        # shared GRU
        self.shared_gru = nn.GRU(
            input_size=self.local_fuse_out_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=self.gru_num_layers,
            batch_first=True,
        )

        # GAT layer
        self.gat1 = GATConv(
            in_channels=self.gru_hidden_dim,
            out_channels=self.gat_hidden_dim,
            heads=1,
            concat=True,
            dropout=gat_dropout,
            add_self_loops=self.use_self_loops,
        )
        self.gat_activation = nn.ReLU()

        # global readout
        self.readout_net = build_mlp(
            input_dim=self.num_agents * self.gat_hidden_dim,
            hidden_dims=readout_hidden_dims,
            output_dim=self.readout_dim,
            activation=nn.ReLU,
        )
        init_linear_weights(self.readout_net)

        # shared value body/head
        value_input_dim = self.gat_hidden_dim + self.readout_dim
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

    def _format_hidden(
        self,
        hidden: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if hidden is None:
            return torch.zeros(
                self.gru_num_layers,
                batch_size,
                self.gru_hidden_dim,
                device=device,
                dtype=dtype,
            )

        if hidden.dim() == 1:
            if hidden.shape[0] != self.gru_hidden_dim:
                raise ValueError(
                    f"Hidden dim mismatch: expected {self.gru_hidden_dim}, got {hidden.shape[0]}"
                )
            h = hidden.view(1, 1, self.gru_hidden_dim).to(device=device, dtype=dtype)
            if batch_size != 1:
                h = h.expand(1, batch_size, self.gru_hidden_dim).contiguous()

        elif hidden.dim() == 2:
            if hidden.shape[0] != batch_size or hidden.shape[1] != self.gru_hidden_dim:
                raise ValueError(
                    f"Hidden shape mismatch: expected ({batch_size}, {self.gru_hidden_dim}), "
                    f"got {tuple(hidden.shape)}"
                )
            h = hidden.unsqueeze(0).to(device=device, dtype=dtype)

        elif hidden.dim() == 3:
            if hidden.shape != (self.gru_num_layers, batch_size, self.gru_hidden_dim):
                raise ValueError(
                    f"Hidden shape mismatch: expected "
                    f"({self.gru_num_layers}, {batch_size}, {self.gru_hidden_dim}), "
                    f"got {tuple(hidden.shape)}"
                )
            h = hidden.to(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported hidden shape: {tuple(hidden.shape)}")

        if self.gru_num_layers > 1 and h.shape[0] == 1:
            h = h.expand(self.gru_num_layers, batch_size, self.gru_hidden_dim).contiguous()

        return h

    def _restore_value_shape(self, value_seq: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "single":
            return value_seq.squeeze(0).squeeze(0)
        if mode == "batch":
            return value_seq.squeeze(1)
        if mode == "sequence":
            return value_seq
        raise ValueError(f"Unknown mode: {mode}")

    def _restore_hidden_shape(self, h: torch.Tensor, mode: str) -> torch.Tensor:
        h_last = h[-1]
        if mode == "single":
            return h_last.squeeze(0)
        if mode in ("batch", "sequence"):
            return h_last
        raise ValueError(f"Unknown mode: {mode}")

    def _build_edge_index(self, device: torch.device) -> torch.Tensor:
        edges = []
        for src in range(self.num_agents):
            for dst in range(self.num_agents):
                if src == dst:
                    continue
                edges.append([src, dst])
        edge_index = torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()
        return edge_index

    def _apply_gat(self, intentions: List[torch.Tensor]) -> List[torch.Tensor]:
        B, T, _ = intentions[0].shape
        device = intentions[0].device
        edge_index = self._build_edge_index(device)

        out_nodes = []
        for b in range(B):
            row_nodes = []
            for t in range(T):
                x_bt = torch.stack(
                    [intentions[0][b, t], intentions[1][b, t], intentions[2][b, t]],
                    dim=0,
                )  # (3, H)

                h1 = self.gat1(x_bt, edge_index)
                h1 = self.gat_activation(h1)
                row_nodes.append(h1)

            row_nodes = torch.stack(row_nodes, dim=0)  # (T, 3, gat_hidden_dim)
            out_nodes.append(row_nodes)

        out_nodes = torch.stack(out_nodes, dim=0)  # (B, T, 3, gat_hidden_dim)
        return [out_nodes[:, :, i, :] for i in range(self.num_agents)]

    def forward(
        self,
        obs_list: List[torch.Tensor],
        act_list: List[torch.Tensor],
        hidden_list: Optional[List[Optional[torch.Tensor]]] = None,
        return_aux: bool = False,
    ):
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")
        if len(act_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(act_list)}")

        if hidden_list is None:
            hidden_list = [None] * self.num_agents
        if len(hidden_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} hidden states, got {len(hidden_list)}")

        obs_seq_inputs = []
        act_seq_inputs = []
        modes = []
        batch_sizes = []
        seq_lens = []

        for i in range(self.num_agents):
            obs_seq, mode_obs = self._to_sequence(obs_list[i])
            act_seq, mode_act = self._to_sequence(act_list[i])

            if mode_obs != mode_act:
                raise ValueError(f"Obs/action mode mismatch at agent {i}: {mode_obs} vs {mode_act}")
            if obs_seq.shape[:2] != act_seq.shape[:2]:
                raise ValueError(
                    f"Obs/action shape mismatch at agent {i}: {tuple(obs_seq.shape)} vs {tuple(act_seq.shape)}"
                )

            obs_seq_inputs.append(obs_seq)
            act_seq_inputs.append(act_seq)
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
        device = obs_seq_inputs[0].device
        dtype = obs_seq_inputs[0].dtype

        local_feats = []
        obs_feats = []
        act_feats = []

        for i in range(self.num_agents):
            obs_i = obs_seq_inputs[i]
            act_i = act_seq_inputs[i]

            obs_i_flat = obs_i.reshape(batch_size * seq_len, -1)
            act_i_flat = act_i.reshape(batch_size * seq_len, -1)

            obs_feat_flat = self.local_obs_encoders[i](obs_i_flat)
            act_feat_flat = self.local_action_encoders[i](act_i_flat)

            fused_flat = torch.cat([obs_feat_flat, act_feat_flat], dim=-1)
            fused_flat = self.local_fuse_nets[i](fused_flat)

            obs_feats.append(obs_feat_flat.reshape(batch_size, seq_len, self.local_obs_out_dim))
            act_feats.append(act_feat_flat.reshape(batch_size, seq_len, self.local_action_out_dim))
            local_feats.append(fused_flat.reshape(batch_size, seq_len, self.local_fuse_out_dim))

        intentions = []
        new_hidden_list = []

        for i in range(self.num_agents):
            h0_i = self._format_hidden(
                hidden=hidden_list[i],
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )
            out_i, hn_i = self.shared_gru(local_feats[i], h0_i)
            intentions.append(out_i)
            new_hidden_list.append(self._restore_hidden_shape(hn_i, mode))

        node_embeddings = self._apply_gat(intentions)

        joint_nodes = torch.cat(node_embeddings, dim=-1)
        joint_nodes_flat = joint_nodes.reshape(batch_size * seq_len, -1)
        readout_flat = self.readout_net(joint_nodes_flat)
        readout = readout_flat.reshape(batch_size, seq_len, self.readout_dim)

        values = []
        for i in range(self.num_agents):
            vi_input = torch.cat([node_embeddings[i], readout], dim=-1)
            vi_input_flat = vi_input.reshape(batch_size * seq_len, -1)

            v_body_flat = self.value_body(vi_input_flat)
            v_flat = self.value_head(v_body_flat).squeeze(-1)
            v_seq = v_flat.reshape(batch_size, seq_len)

            v_restored = self._restore_value_shape(v_seq, mode)
            values.append(v_restored)

        if return_aux:
            aux = {
                "obs_feats": obs_feats,
                "act_feats": act_feats,
                "local_feats": local_feats,
                "intentions": intentions,
                "node_embeddings": node_embeddings,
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
    ) -> List[torch.Tensor]:
        if device is None:
            device = next(self.parameters()).device

        hidden_list = []
        for _ in range(self.num_agents):
            if batch_size == 1:
                h = torch.zeros(self.gru_hidden_dim, device=device, dtype=dtype)
            else:
                h = torch.zeros(batch_size, self.gru_hidden_dim, device=device, dtype=dtype)
            hidden_list.append(h)
        return hidden_list

    @torch.no_grad()
    def reset_hidden_by_done(
        self,
        hidden_list: List[torch.Tensor],
        done: torch.Tensor,
    ) -> List[torch.Tensor]:
        new_hidden_list = []

        for h in hidden_list:
            if h.dim() == 1:
                if bool(done.item()) if done.numel() == 1 else bool(done[0].item()):
                    new_hidden_list.append(torch.zeros_like(h))
                else:
                    new_hidden_list.append(h)
            elif h.dim() == 2:
                done_mask = done.view(-1, 1).to(h.device)
                new_hidden_list.append(h * (1.0 - done_mask))
            else:
                raise ValueError(f"Unsupported hidden shape for reset: {tuple(h.shape)}")

        return new_hidden_list