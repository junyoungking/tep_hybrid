"""
CTDECriticWrapper
-----------------
CentralCriticObsOnly (joint_obs → scalar) 를
HybridCritic 과 동일한 인터페이스로 감싸는 모델.

기존 hybrid trainer 를 수정 없이 그대로 사용 가능.
"""
import torch
import torch.nn as nn
from typing import List, Optional


class CTDECriticWrapper(nn.Module):
    """
    CentralCriticObsOnly 를 HybridCritic 인터페이스로 감싸는 wrapper.

    HybridCritic 과 동일하게 제공하는 메서드:
        forward(obs_list, prev_act_list, hidden_list, return_aux)
            -> (values_list, new_hidden_list)
        init_hidden(batch_size, device) -> List[None]

    내부적으로 obs_list 를 concat 해 joint_obs 를 만들어 CTDE critic 에 전달.
    prev_act_list / hidden_list 는 무시 (CTDE critic 은 불필요).
    반환되는 value 는 모든 에이전트에 동일하게 복제.
    """

    def __init__(self, critic: nn.Module, num_agents: int = 3):
        super().__init__()
        self.critic = critic
        self.num_agents = num_agents

    def forward(
        self,
        obs_list: List[torch.Tensor],
        prev_act_list: Optional[List[torch.Tensor]] = None,   # 무시
        hidden_list: Optional[List] = None,                    # 무시
        return_aux: bool = False,
    ):
        """
        Parameters
        ----------
        obs_list : List[Tensor]
            각 에이전트 관측. dim 에 따라 single/batch/sequence 처리.
            - single   : (D,)
            - batch    : (B, D)
            - sequence : (B, T, D)

        Returns
        -------
        values_list : List[Tensor]  동일 value 를 num_agents 개 복제
        new_hidden  : List[None]    HybridCritic 호환용 (항상 None)
        """
        x = obs_list[0]

        if x.dim() == 1:
            # single step: (D,) → joint (1, J) → scalar
            joint = torch.cat(obs_list, dim=-1).unsqueeze(0)   # (1, J)
            v = self.critic(joint).squeeze(-1).squeeze(-1)      # scalar
            values = [v] * self.num_agents

        elif x.dim() == 2:
            # batch: (B, D) → joint (B, J) → (B,)
            joint = torch.cat(obs_list, dim=-1)                 # (B, J)
            v = self.critic(joint)                              # (B,)
            values = [v] * self.num_agents

        elif x.dim() == 3:
            # sequence: (B, T, D) → joint (B*T, J) → (B, T)
            B, T, _ = x.shape
            joint = torch.cat(obs_list, dim=-1).reshape(B * T, -1)  # (B*T, J)
            v = self.critic(joint).reshape(B, T)                     # (B, T)
            values = [v] * self.num_agents

        else:
            raise ValueError(f"Unsupported obs dim: {x.dim()}")

        new_hidden = [None] * self.num_agents

        if return_aux:
            return values, new_hidden, {}
        return values, new_hidden

    @torch.no_grad()
    def init_hidden(self, batch_size: int = 1, device=None) -> List[None]:
        """HybridCritic.init_hidden() 호환용. CTDE critic 은 hidden 없음."""
        return [None] * self.num_agents
