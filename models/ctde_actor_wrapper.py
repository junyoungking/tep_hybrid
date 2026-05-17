"""
CTDEActorWrapper
----------------
3개의 독립 MLP actor 를 HybridActor 와 동일한 인터페이스로 감싸는 모델.

기존 hybrid trainer 를 수정 없이 그대로 사용 가능.

CTDE actor model 은 forward 시 (mu, std) 를 반환한다고 가정.
즉 actor(obs) -> (mu, std)
"""
import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import List, Optional, Tuple


class CTDEActorWrapper(nn.Module):
    """
    3 개의 독립 CTDE actor MLP 를 HybridActor 인터페이스로 감싸는 wrapper.

    HybridActor 와 동일하게 제공하는 메서드:
        act(obs_list, deterministic) -> (actions_list, logps_list)
        evaluate_actions(obs_list, act_list) -> (logp_list, entropy_list, None, None)
    """

    def __init__(self, actors: List[nn.Module], log_std_min: float = -5.0, log_std_max: float = 2.0):
        super().__init__()
        self.actors = nn.ModuleList(actors)
        self.num_agents = len(actors)
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def _dist(self, actor: nn.Module, obs: torch.Tensor):
        """actor(obs) -> (mu, std) 로부터 Normal distribution 생성."""
        mu, std = actor(obs)
        std = torch.clamp(std, min=1e-6)
        return Normal(mu, std)

    @torch.no_grad()
    def act(
        self,
        obs_list: List[torch.Tensor],
        deterministic: bool = False,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        HybridActor.act() 와 동일한 시그니처.

        Returns:
            actions_list : List[Tensor]  각 에이전트 action
            logps_list   : List[Tensor]  각 에이전트 log probability (scalar)
        """
        actions, logps = [], []
        for i, actor in enumerate(self.actors):
            dist = self._dist(actor, obs_list[i])
            act = dist.mean if deterministic else dist.sample()
            act = torch.clamp(act, -1.0, 1.0)
            logp = dist.log_prob(act).sum(dim=-1)
            actions.append(act)
            logps.append(logp)
        return actions, logps

    def evaluate_actions(
        self,
        obs_list: List[torch.Tensor],
        act_list: List[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], None, None]:
        """
        HybridActor.evaluate_actions() 와 동일한 시그니처.

        Returns:
            logp_list    : List[Tensor]  log π(a|o)  shape (T,) or (B*T,)
            entropy_list : List[Tensor]  entropy     shape (T,)
            None, None   : HybridActor 와 호환성 유지
        """
        logps, entropies = [], []
        for i, actor in enumerate(self.actors):
            dist = self._dist(actor, obs_list[i])
            logp    = dist.log_prob(act_list[i]).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)
            logps.append(logp)
            entropies.append(entropy)
        return logps, entropies, None, None
