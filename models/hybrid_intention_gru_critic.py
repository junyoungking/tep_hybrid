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


class HybridIntentionGRUCritic(nn.Module):
    """
    3-agent critic with:
      - local obs/action preprocess per agent
      - shared GRU intention generator
      - shared intention aggregation
      - local value heads

    구조:
      p_i = local_pre_i([obs_i, act_i])
      I_i, h_i = shared_gru(p_i, h_i)
      A = intention_agg([I_1, I_2, I_3])
      V_i = value_head_i([A, I_i])

    입력 obs/act 형태:
      1) step input:
         obs_i: (obs_dim_i,)
         act_i: (act_dim_i,)
         hidden_i: (gru_hidden_dim,)
      2) batch input:
         obs_i: (B, obs_dim_i)
         act_i: (B, act_dim_i)
         hidden_i: (B, gru_hidden_dim)
      3) sequence input:
         obs_i: (B, T, obs_dim_i)
         act_i: (B, T, act_dim_i)
         hidden_i: (B, gru_hidden_dim)

    반환:
      values: List[Tensor]
      new_hidden_list: List[Tensor]
    """

    def __init__(
        self,
        obs_dims: Sequence[int],
        act_dims: Sequence[int],
        local_pre_hidden_dims: Sequence[int] = (128,),
        local_pre_out_dim: int = 128,
        gru_hidden_dim: int = 128,
        gru_num_layers: int = 1,
        agg_hidden_dims: Sequence[int] = (128,),
        agg_out_dim: int = 128,
        local_value_hidden_dims: Sequence[int] = (64,),
    ):
        super().__init__()

        if len(obs_dims) != 3 or len(act_dims) != 3:
            raise ValueError(
                f"HybridIntentionGRUCritic expects exactly 3 agents, "
                f"got obs_dims={len(obs_dims)}, act_dims={len(act_dims)}"
            )

        self.num_agents = 3
        self.obs_dims = list(obs_dims)
        self.act_dims = list(act_dims)
        self.local_pre_out_dim = int(local_pre_out_dim)
        self.gru_hidden_dim = int(gru_hidden_dim)
        self.gru_num_layers = int(gru_num_layers)
        self.agg_out_dim = int(agg_out_dim)

        # --------------------------------------------------
        # agent별 local preprocess
        # 입력: [obs_i, act_i]
        # 출력: local feature p_i
        # --------------------------------------------------
        self.local_preprocessors = nn.ModuleList()
        for obs_dim, act_dim in zip(self.obs_dims, self.act_dims):
            net = build_mlp(
                input_dim=obs_dim + act_dim,
                hidden_dims=local_pre_hidden_dims,
                output_dim=self.local_pre_out_dim,
                activation=nn.ReLU,
            )
            init_linear_weights(net)
            self.local_preprocessors.append(net)

        # --------------------------------------------------
        # shared GRU
        # 입력: p_i
        # 출력: intention_i (gru hidden output)
        # --------------------------------------------------
        self.shared_gru = nn.GRU(
            input_size=self.local_pre_out_dim,
            hidden_size=self.gru_hidden_dim,
            num_layers=self.gru_num_layers,
            batch_first=True,
        )

        # --------------------------------------------------
        # shared intention aggregation
        # concat(I_1, I_2, I_3) -> A
        # --------------------------------------------------
        self.intention_agg = build_mlp(
            input_dim=self.num_agents * self.gru_hidden_dim,
            hidden_dims=agg_hidden_dims,
            output_dim=self.agg_out_dim,
            activation=nn.ReLU,
        )
        init_linear_weights(self.intention_agg)

        # --------------------------------------------------
        # local value heads
        # 입력: concat(A, I_i)
        # 출력: V_i
        # --------------------------------------------------
        self.value_bodies = nn.ModuleList()
        self.value_heads = nn.ModuleList()

        value_input_dim = self.agg_out_dim + self.gru_hidden_dim

        for _ in range(self.num_agents):
            if len(local_value_hidden_dims) > 0:
                body = build_mlp(
                    input_dim=value_input_dim,
                    hidden_dims=local_value_hidden_dims[:-1],
                    output_dim=local_value_hidden_dims[-1],
                    activation=nn.ReLU,
                )
                init_linear_weights(body)
                body_out_dim = local_value_hidden_dims[-1]
            else:
                body = nn.Identity()
                body_out_dim = value_input_dim

            head = nn.Linear(body_out_dim, 1)
            nn.init.orthogonal_(head.weight, gain=1.0)
            nn.init.constant_(head.bias, 0.0)

            self.value_bodies.append(body)
            self.value_heads.append(head)

    # ======================================================
    # shape helpers
    # ======================================================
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
        """
        single   (D,)     -> (1, 1, D)
        batch    (B, D)   -> (B, 1, D)
        sequence (B, T, D)-> (B, T, D)
        """
        mode = self._infer_mode(x)

        if mode == "single":
            x = x.unsqueeze(0).unsqueeze(0)
        elif mode == "batch":
            x = x.unsqueeze(1)
        elif mode == "sequence":
            pass

        return x, mode

    def _format_hidden(
        self,
        hidden: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """
        반환 shape: (num_layers, B, H)

        허용 입력:
          None
          (H,)
          (B, H)
          (num_layers, B, H)
        """
        if hidden is None:
            return torch.zeros(
                self.gru_num_layers,
                batch_size,
                self.gru_hidden_dim,
                device=device,
                dtype=dtype,
            )

        if hidden.dim() == 1:
            # (H,) -> (1, 1, H) -> expand num_layers if needed
            if hidden.shape[0] != self.gru_hidden_dim:
                raise ValueError(
                    f"Hidden dim mismatch: expected {self.gru_hidden_dim}, got {hidden.shape[0]}"
                )
            h = hidden.view(1, 1, self.gru_hidden_dim).to(device=device, dtype=dtype)
            if batch_size != 1:
                h = h.expand(1, batch_size, self.gru_hidden_dim).contiguous()

        elif hidden.dim() == 2:
            # (B, H) -> (1, B, H)
            if hidden.shape[-1] != self.gru_hidden_dim:
                raise ValueError(
                    f"Hidden dim mismatch: expected {self.gru_hidden_dim}, got {hidden.shape[-1]}"
                )
            if hidden.shape[0] != batch_size:
                raise ValueError(
                    f"Hidden batch mismatch: expected batch={batch_size}, got {hidden.shape[0]}"
                )
            h = hidden.unsqueeze(0).to(device=device, dtype=dtype)

        elif hidden.dim() == 3:
            # (L, B, H)
            if hidden.shape[0] != self.gru_num_layers:
                raise ValueError(
                    f"Hidden num_layers mismatch: expected {self.gru_num_layers}, got {hidden.shape[0]}"
                )
            if hidden.shape[1] != batch_size:
                raise ValueError(
                    f"Hidden batch mismatch: expected batch={batch_size}, got {hidden.shape[1]}"
                )
            if hidden.shape[2] != self.gru_hidden_dim:
                raise ValueError(
                    f"Hidden dim mismatch: expected {self.gru_hidden_dim}, got {hidden.shape[2]}"
                )
            h = hidden.to(device=device, dtype=dtype)

        else:
            raise ValueError(f"Unsupported hidden shape: {tuple(hidden.shape)}")

        if self.gru_num_layers > 1 and h.shape[0] == 1:
            h = h.expand(self.gru_num_layers, batch_size, self.gru_hidden_dim).contiguous()

        return h

    def _restore_value_shape(self, value_seq: torch.Tensor, mode: str) -> torch.Tensor:
        """
        입력: value_seq shape = (B, T)
        복원:
          single   -> scalar tensor ()
          batch    -> (B,)
          sequence -> (B, T)
        """
        if mode == "single":
            return value_seq.squeeze(0).squeeze(0)
        elif mode == "batch":
            return value_seq.squeeze(1)
        elif mode == "sequence":
            return value_seq
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _restore_hidden_shape(self, h: torch.Tensor, mode: str) -> torch.Tensor:
        """
        입력: h shape = (L, B, H)
        복원:
          single   -> (H,)
          batch    -> (B, H)
          sequence -> (B, H)   # 마지막 timestep hidden
        """
        h_last = h[-1]  # (B, H)

        if mode == "single":
            return h_last.squeeze(0)
        elif mode in ("batch", "sequence"):
            return h_last
        else:
            raise ValueError(f"Unknown mode: {mode}")

    # ======================================================
    # core forward
    # ======================================================
    def forward(
        self,
        obs_list: List[torch.Tensor],
        act_list: List[torch.Tensor],
        hidden_list: Optional[List[Optional[torch.Tensor]]] = None,
        return_aux: bool = False,
    ):
        """
        입력:
          obs_list:   len=3
          act_list:   len=3
          hidden_list len=3 or None

        반환:
          values: List[Tensor]
          new_hidden_list: List[Tensor]

        return_aux=True면 aux dict도 함께 반환
        """
        if len(obs_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} observations, got {len(obs_list)}")
        if len(act_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} actions, got {len(act_list)}")

        if hidden_list is None:
            hidden_list = [None] * self.num_agents
        if len(hidden_list) != self.num_agents:
            raise ValueError(f"Expected {self.num_agents} hidden states, got {len(hidden_list)}")

        seq_inputs = []
        modes = []
        batch_sizes = []
        seq_lens = []

        # ------------------------------------------
        # obs/action -> sequence format
        # ------------------------------------------
        for i in range(self.num_agents):
            obs_seq, mode_obs = self._to_sequence(obs_list[i])
            act_seq, mode_act = self._to_sequence(act_list[i])

            if mode_obs != mode_act:
                raise ValueError(
                    f"Agent {i}: obs/action mode mismatch: obs={mode_obs}, act={mode_act}"
                )
            if obs_seq.shape[:2] != act_seq.shape[:2]:
                raise ValueError(
                    f"Agent {i}: obs/action shape mismatch: obs={tuple(obs_seq.shape)}, act={tuple(act_seq.shape)}"
                )

            x_i = torch.cat([obs_seq, act_seq], dim=-1)  # (B, T, obs+act)
            seq_inputs.append(x_i)
            modes.append(mode_obs)
            batch_sizes.append(x_i.shape[0])
            seq_lens.append(x_i.shape[1])

        if len(set(modes)) != 1:
            raise ValueError(f"All agents must share same input mode, got {modes}")
        if len(set(batch_sizes)) != 1:
            raise ValueError(f"All agents must share same batch size, got {batch_sizes}")
        if len(set(seq_lens)) != 1:
            raise ValueError(f"All agents must share same sequence length, got {seq_lens}")

        mode = modes[0]
        batch_size = batch_sizes[0]
        seq_len = seq_lens[0]
        device = seq_inputs[0].device
        dtype = seq_inputs[0].dtype

        # ------------------------------------------
        # local preprocess
        # ------------------------------------------
        local_feats = []
        for i in range(self.num_agents):
            x_i = seq_inputs[i]  # (B, T, D)
            x_i_flat = x_i.reshape(batch_size * seq_len, -1)
            p_i_flat = self.local_preprocessors[i](x_i_flat)
            p_i = p_i_flat.reshape(batch_size, seq_len, self.local_pre_out_dim)
            local_feats.append(p_i)

        # ------------------------------------------
        # shared GRU -> agent별 intention 생성
        # shared weights, separate hidden
        # ------------------------------------------
        intentions = []
        new_hidden_list = []

        for i in range(self.num_agents):
            h0_i = self._format_hidden(
                hidden=hidden_list[i],
                batch_size=batch_size,
                device=device,
                dtype=dtype,
            )  # (L, B, H)

            out_i, hn_i = self.shared_gru(local_feats[i], h0_i)
            # out_i: (B, T, H)
            # hn_i : (L, B, H)

            intentions.append(out_i)
            new_hidden_list.append(self._restore_hidden_shape(hn_i, mode))

        # ------------------------------------------
        # intention aggregation
        # 각 timestep마다 [I1_t, I2_t, I3_t] concat
        # ------------------------------------------
        joint_intention = torch.cat(intentions, dim=-1)  # (B, T, 3H)
        joint_intention_flat = joint_intention.reshape(batch_size * seq_len, -1)
        agg_flat = self.intention_agg(joint_intention_flat)
        agg = agg_flat.reshape(batch_size, seq_len, self.agg_out_dim)  # (B, T, A)

        # ------------------------------------------
        # value heads
        # V_i = value_head_i([A, I_i])
        # ------------------------------------------
        values = []
        for i in range(self.num_agents):
            vi_input = torch.cat([agg, intentions[i]], dim=-1)  # (B, T, A+H)
            vi_input_flat = vi_input.reshape(batch_size * seq_len, -1)

            v_body_flat = self.value_bodies[i](vi_input_flat)
            v_flat = self.value_heads[i](v_body_flat).squeeze(-1)  # (B*T,)
            v_seq = v_flat.reshape(batch_size, seq_len)            # (B, T)

            v_restored = self._restore_value_shape(v_seq, mode)
            values.append(v_restored)

        if return_aux:
            aux = {
                "local_feats": local_feats,          # each (B, T, local_pre_out_dim)
                "intentions": intentions,            # each (B, T, gru_hidden_dim)
                "joint_intention": joint_intention,  # (B, T, 3H)
                "agg": agg,                          # (B, T, agg_out_dim)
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
        """
        done shape:
          - scalar bool tensor / ()
          - (B,)

        hidden_list 원소 shape:
          - (H,)
          - (B, H)
        """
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