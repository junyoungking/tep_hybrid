import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Sequence, Tuple, Optional

from torch_geometric.nn import GATConv


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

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


# ──────────────────────────────────────────────
# Gradient Reversal Layer
# ──────────────────────────────────────────────

class _GRLFunction(torch.autograd.Function):
    """
    Forward: identity
    Backward: gradient에 -lambda 곱해서 역전파
    → intention이 agent type을 예측하지 못하도록 강제
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_: float) -> torch.Tensor:
        ctx.lambda_ = lambda_
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    return _GRLFunction.apply(x, lambda_)


# ──────────────────────────────────────────────
# Critic
# ──────────────────────────────────────────────

class HybridIntentionGRUGATObsOnlyCritic(nn.Module):
    """
    Hybrid GRU + GAT critic with BIM (Behavioral Intention Module).

    논문 구조:
        [obs_i, prev_act_i]
            → local_preprocessors[i]  (intratype, obs+act → local feature)
            → shared_gru              (cross-type, temporal)
            → f_B                     (cross-type MLP, GRU out → intention h_B)
            ├─→ GRL → type_predictor  → L_CE  (type prediction loss)
            └─→ GAT aggregation       → readout → value

    파라미터
    ----------
    intention_dim : int
        f_B의 출력 차원 (h_B). None이면 gru_hidden_dim과 동일.
    f_b_hidden_dims : Sequence[int]
        f_B MLP의 hidden layer 크기.
    grl_lambda : float
        GRL에서 gradient에 곱하는 lambda. 보통 1.0 고정,
        loss 스케일은 trainer의 lambda2(=0.005)로 조절.
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        act_dims: Sequence[int],
        local_pre_hidden_dims: Sequence[int] = (128,),
        local_pre_out_dim: int = 128,
        gru_hidden_dim: int = 128,
        gru_num_layers: int = 1,
        # ── f_B (GRU → intention) ──────────────────
        intention_dim: Optional[int] = None,      # None → gru_hidden_dim
        f_b_hidden_dims: Sequence[int] = (),      # () → linear projection만
        # ── GRL ────────────────────────────────────
        grl_lambda: float = 1.0,
        # ── GAT ────────────────────────────────────
        gat_hidden_dim: int = 128,
        gat_heads: int = 2,
        # ── readout / value ─────────────────────────
        readout_hidden_dims: Sequence[int] = (128,),
        readout_dim: int = 128,
        local_value_hidden_dims: Sequence[int] = (64,),
        use_self_loops: bool = True,
        gat_dropout: float = 0.0,
    ):
        super().__init__()

        if len(obs_dims) != 3:
            raise ValueError(
                f"Expects exactly 3 agents, got obs_dims={len(obs_dims)}"
            )

        self.num_agents   = 3
        self.obs_dims     = list(obs_dims)
        self.act_dims     = list(act_dims)
        self.gru_hidden_dim  = int(gru_hidden_dim)
        self.gru_num_layers  = int(gru_num_layers)
        self.local_pre_out_dim = int(local_pre_out_dim)
        self.intention_dim   = int(intention_dim) if intention_dim is not None else int(gru_hidden_dim)
        self.grl_lambda      = float(grl_lambda)
        self.gat_hidden_dim  = int(gat_hidden_dim)
        self.gat_heads       = int(gat_heads)
        self.readout_dim     = int(readout_dim)
        self.use_self_loops  = bool(use_self_loops)

        # ── local preprocessors (intratype: obs+act → local feature) ──
        self.local_preprocessors = nn.ModuleList()
        for obs_dim, act_dim in zip(self.obs_dims, self.act_dims):
            net = build_mlp(
                input_dim=obs_dim + act_dim,
                hidden_dims=local_pre_hidden_dims,
                output_dim=self.local_pre_out_dim,
            )
            init_linear_weights(net)
            self.local_preprocessors.append(net)

        # ── shared GRU (cross-type) ────────────────────────────────────
        self.shared_gru = nn.GRU(
            input_size=self.local_pre_out_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=self.gru_num_layers,
            batch_first=True,
        )

        # ── f_B: GRU output → behavioral intention h_B (cross-type) ───
        self.f_B = build_mlp(
            input_dim=self.gru_hidden_dim,
            hidden_dims=f_b_hidden_dims,
            output_dim=self.intention_dim,
        )
        init_linear_weights(self.f_B)

        # ── Type predictor (GRL 뒤) ────────────────────────────────────
        # h_B → num_agents 분류 (TEP: 3 agents = 3 types)
        self.type_predictor = build_mlp(
            input_dim=self.intention_dim,
            hidden_dims=(64,),
            output_dim=self.num_agents,  # num_types = num_agents (TEP: 모두 다른 타입)
        )
        init_linear_weights(self.type_predictor)

        # ── GAT (cross-type, intention aggregation) ────────────────────
        self.gat1 = GATConv(
            in_channels=self.intention_dim,   # ← f_B 출력이 GAT 입력
            out_channels=self.gat_hidden_dim,
            heads=1,
            concat=True,
            dropout=gat_dropout,
            add_self_loops=self.use_self_loops,
        )
        self.gat_activation = nn.ReLU()

        # ── Global readout ─────────────────────────────────────────────
        self.readout_net = build_mlp(
            input_dim=self.num_agents * self.gat_hidden_dim,
            hidden_dims=readout_hidden_dims,
            output_dim=self.readout_dim,
        )
        init_linear_weights(self.readout_net)

        # ── Value head (shared) ────────────────────────────────────────
        value_input_dim = self.gat_hidden_dim + self.readout_dim

        if len(local_value_hidden_dims) > 0:
            self.value_body = build_mlp(
                input_dim=value_input_dim,
                hidden_dims=local_value_hidden_dims[:-1],
                output_dim=local_value_hidden_dims[-1],
            )
            init_linear_weights(self.value_body)
            body_out_dim = local_value_hidden_dims[-1]
        else:
            self.value_body = nn.Identity()
            body_out_dim = value_input_dim

        self.value_head = nn.Linear(body_out_dim, 1)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.constant_(self.value_head.bias, 0.0)

    # ──────────────────────────────────────────
    # Internal utilities
    # ──────────────────────────────────────────

    def _to_sequence(self, x: torch.Tensor) -> Tuple[torch.Tensor, str]:
        if x.dim() == 1:
            return x.unsqueeze(0).unsqueeze(0), "single"
        if x.dim() == 2:
            return x.unsqueeze(1), "batch"
        if x.dim() == 3:
            return x, "sequence"
        raise ValueError(f"Unsupported shape: {tuple(x.shape)}")

    def _format_hidden(
        self,
        hidden: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        if hidden is None:
            return torch.zeros(
                self.gru_num_layers, batch_size, self.gru_hidden_dim,
                device=device, dtype=dtype,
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

    def _restore_value_shape(self, v: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "single":   return v.squeeze(0).squeeze(0)
        if mode == "batch":    return v.squeeze(1)
        if mode == "sequence": return v
        raise ValueError(f"Unknown mode: {mode}")

    def _restore_hidden_shape(self, h: torch.Tensor, mode: str) -> torch.Tensor:
        h_last = h[-1]
        if mode == "single":              return h_last.squeeze(0)
        if mode in ("batch", "sequence"): return h_last
        raise ValueError(f"Unknown mode: {mode}")

    def _build_edge_index(self, device: torch.device) -> torch.Tensor:
        edges = [
            [src, dst]
            for src in range(self.num_agents)
            for dst in range(self.num_agents)
            if src != dst
        ]
        return torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()

    def _apply_gat(self, h_B_list: List[torch.Tensor]) -> List[torch.Tensor]:
        """h_B (intention) → GAT aggregated node embeddings"""
        B, T, _ = h_B_list[0].shape
        device = h_B_list[0].device
        edge_index = self._build_edge_index(device)

        out_nodes = []
        for b in range(B):
            row = []
            for t in range(T):
                x_bt = torch.stack(
                    [h_B_list[i][b, t] for i in range(self.num_agents)], dim=0
                )  # (3, intention_dim)
                h = self.gat_activation(self.gat1(x_bt, edge_index))  # (3, gat_hidden_dim)
                row.append(h)
            out_nodes.append(torch.stack(row, dim=0))  # (T, 3, gat_hidden_dim)

        out = torch.stack(out_nodes, dim=0)  # (B, T, 3, gat_hidden_dim)
        return [out[:, :, i, :] for i in range(self.num_agents)]

    def _compute_type_ce_loss(
        self,
        h_B_list: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        GRL + type prediction cross-entropy loss.

        각 agent i의 type label = i (TEP: 3 agents, 모두 다른 타입)
        h_B shape: (B, T, intention_dim)
        """
        ce_losses = []
        for i, h_B_i in enumerate(h_B_list):
            B, T, D = h_B_i.shape
            h_flat = h_B_i.reshape(B * T, D)

            # GRL: backward 시 gradient 부호 반전
            h_reversed = grad_reverse(h_flat, self.grl_lambda)

            # type 예측
            logits = self.type_predictor(h_reversed)  # (B*T, num_agents)

            # label: 모든 timestep에서 agent i의 type = i
            labels = torch.full(
                (B * T,), fill_value=i, dtype=torch.long, device=h_flat.device
            )

            ce_losses.append(F.cross_entropy(logits, labels))

        return torch.stack(ce_losses).mean()

    # ──────────────────────────────────────────
    # Forward
    # ──────────────────────────────────────────

    def forward(
        self,
        obs_list: List[torch.Tensor],
        prev_act_list: List[torch.Tensor],
        hidden_list: Optional[List[Optional[torch.Tensor]]] = None,
        return_aux: bool = False,
    ):
        """
        Returns
        -------
        values      : List[Tensor]  per-agent value estimates
        new_hiddens : List[Tensor]  updated GRU hidden states
        loss_ce     : Tensor        type prediction CE loss (scalar)
                                    → trainer에서 lambda2 * loss_ce 추가
        aux         : dict          (return_aux=True 일 때만)
        """
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} obs, got {len(obs_list)}")

        if hidden_list is None:
            hidden_list = [None] * self.num_agents

        # ── 입력 shape 통일 ──────────────────────────────────────────
        modes, batch_sizes, seq_lens = [], [], []
        for obs_i in obs_list:
            seq_i, mode_i = self._to_sequence(obs_i)
            modes.append(mode_i)
            batch_sizes.append(seq_i.shape[0])
            seq_lens.append(seq_i.shape[1])

        assert len(set(modes)) == 1,       f"Mode mismatch: {modes}"
        assert len(set(batch_sizes)) == 1, f"Batch size mismatch: {batch_sizes}"
        assert len(set(seq_lens)) == 1,    f"Seq len mismatch: {seq_lens}"

        mode       = modes[0]
        batch_size = batch_sizes[0]
        seq_len    = seq_lens[0]
        device     = obs_list[0].device
        dtype      = obs_list[0].dtype

        # ── Local preprocessors (intratype) ─────────────────────────
        local_feats = []
        for i in range(self.num_agents):
            obs_seq, _  = self._to_sequence(obs_list[i])
            act_seq, _  = self._to_sequence(prev_act_list[i])
            x_i         = torch.cat([obs_seq, act_seq], dim=-1)          # (B, T, obs+act)
            x_flat      = x_i.reshape(batch_size * seq_len, -1)
            p_flat      = self.local_preprocessors[i](x_flat)
            local_feats.append(p_flat.reshape(batch_size, seq_len, self.local_pre_out_dim))

        # ── Shared GRU (cross-type) ──────────────────────────────────
        gru_outs    = []
        new_hiddens = []
        for i in range(self.num_agents):
            h0 = self._format_hidden(hidden_list[i], batch_size, device, dtype)
            out_i, hn_i = self.shared_gru(local_feats[i], h0)  # (B, T, gru_hidden)
            gru_outs.append(out_i)
            new_hiddens.append(self._restore_hidden_shape(hn_i, mode))

        # ── f_B: GRU output → behavioral intention h_B ──────────────
        h_B_list = []
        for i in range(self.num_agents):
            out_flat = gru_outs[i].reshape(batch_size * seq_len, self.gru_hidden_dim)
            h_B_flat = self.f_B(out_flat)                                # (B*T, intention_dim)
            h_B_list.append(h_B_flat.reshape(batch_size, seq_len, self.intention_dim))

        # ── GRL + Type prediction loss ───────────────────────────────
        #    training 시에만 의미 있음. eval 모드에서도 계산은 되지만
        #    trainer에서 lambda2=0으로 무력화 가능.
        loss_ce = self._compute_type_ce_loss(h_B_list)

        # ── GAT aggregation (h_B → node embeddings) ─────────────────
        node_embeddings = self._apply_gat(h_B_list)   # List[(B, T, gat_hidden)]

        # ── Global readout ───────────────────────────────────────────
        joint = torch.cat(node_embeddings, dim=-1)                       # (B, T, 3*gat_hidden)
        readout_flat = self.readout_net(joint.reshape(batch_size * seq_len, -1))
        readout = readout_flat.reshape(batch_size, seq_len, self.readout_dim)

        # ── Value head (shared) ──────────────────────────────────────
        values = []
        for i in range(self.num_agents):
            vi_input = torch.cat([node_embeddings[i], readout], dim=-1)  # (B, T, gat+readout)
            vi_flat  = vi_input.reshape(batch_size * seq_len, -1)
            v_flat   = self.value_head(self.value_body(vi_flat)).squeeze(-1)
            v_seq    = v_flat.reshape(batch_size, seq_len)
            values.append(self._restore_value_shape(v_seq, mode))

        if return_aux:
            aux = {
                "local_feats":    local_feats,
                "gru_outs":       gru_outs,
                "h_B_list":       h_B_list,
                "node_embeddings": node_embeddings,
                "readout":        readout,
                "loss_ce":        loss_ce,
            }
            return values, new_hiddens, loss_ce, aux

        return values, new_hiddens, loss_ce

    # ──────────────────────────────────────────
    # Hidden state utilities
    # ──────────────────────────────────────────

    @torch.no_grad()
    def init_hidden(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> List[torch.Tensor]:
        if device is None:
            device = next(self.parameters()).device
        return [
            torch.zeros(self.gru_hidden_dim, device=device, dtype=dtype)
            if batch_size == 1
            else torch.zeros(batch_size, self.gru_hidden_dim, device=device, dtype=dtype)
            for _ in range(self.num_agents)
        ]

    @torch.no_grad()
    def reset_hidden_by_done(
        self,
        hidden_list: List[torch.Tensor],
        done: torch.Tensor,
    ) -> List[torch.Tensor]:
        new_list = []
        for h in hidden_list:
            if h.dim() == 1:
                reset = bool(done.item()) if done.numel() == 1 else bool(done[0].item())
                new_list.append(torch.zeros_like(h) if reset else h)
            elif h.dim() == 2:
                mask = done.view(-1, 1).to(h.device)
                new_list.append(h * (1.0 - mask))
            else:
                raise ValueError(f"Unsupported hidden shape: {tuple(h.shape)}")
        return new_list