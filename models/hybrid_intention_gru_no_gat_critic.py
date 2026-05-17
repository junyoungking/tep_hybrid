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


class HybridIntentionGRUNoGATCritic(nn.Module):
    """
    -GAT ablation
    obs_i -> local preprocess_i -> shared GRU -> intention_i -> local value head_i

    주의:
    - global aggregation/readout 없음
    - 새 MLP aggregation 추가 없음
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        local_pre_hidden_dims: Sequence[int] = (128,),
        local_pre_out_dim: int = 128,
        gru_hidden_dim: int = 128,
        gru_num_layers: int = 1,
        local_value_hidden_dims: Sequence[int] = (64,),
    ):
        super().__init__()

        if len(obs_dims) != 3:
            raise ValueError(
                f"HybridIntentionGRUNoGATCritic expects exactly 3 agents, got obs_dims={len(obs_dims)}"
            )

        self.num_agents = 3
        self.obs_dims = list(obs_dims)
        self.local_pre_out_dim = int(local_pre_out_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.gru_num_layers = int(gru_num_layers)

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

        self.shared_gru = nn.GRU(
            input_size=self.local_pre_out_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=self.gru_num_layers,
            batch_first=True,
        )

        value_input_dim = self.gru_hidden_dim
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
            h = hidden.view(1, 1, self.gru_hidden_dim).to(device=device, dtype=dtype)
            if batch_size != 1:
                h = h.expand(1, batch_size, self.gru_hidden_dim).contiguous()
        elif hidden.dim() == 2:
            h = hidden.unsqueeze(0).to(device=device, dtype=dtype)
        elif hidden.dim() == 3:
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

    def forward(
        self,
        obs_list: List[torch.Tensor],
        hidden_list: Optional[List[Optional[torch.Tensor]]] = None,
        return_aux: bool = False,
    ):
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")

        if hidden_list is None:
            hidden_list = [None] * self.num_agents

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
        device = seq_inputs[0].device
        dtype = seq_inputs[0].dtype

        local_feats = []
        for i in range(self.num_agents):
            x_i = seq_inputs[i]
            x_i_flat = x_i.reshape(batch_size * seq_len, -1)
            p_i_flat = self.local_preprocessors[i](x_i_flat)
            p_i = p_i_flat.reshape(batch_size, seq_len, self.local_pre_out_dim)
            local_feats.append(p_i)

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

        values = []
        for i in range(self.num_agents):
            vi_input = intentions[i]
            vi_input_flat = vi_input.reshape(batch_size * seq_len, -1)

            v_body_flat = self.value_body(vi_input_flat)  # shared
            v_flat = self.value_head(v_body_flat).squeeze(-1)
            v_seq = v_flat.reshape(batch_size, seq_len)
            values.append(self._restore_value_shape(v_seq, mode))

        if return_aux:
            aux = {
                "local_feats": local_feats,
                "intentions": intentions,
            }
            return values, new_hidden_list, aux

        return values, new_hidden_list

    @torch.no_grad()
    def init_hidden(self, batch_size: int = 1, device=None, dtype=torch.float32):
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
    def reset_hidden_by_done(self, hidden_list: List[torch.Tensor], done: torch.Tensor):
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