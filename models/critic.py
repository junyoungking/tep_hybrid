import torch
import torch.nn as nn


class Critic(nn.Module):
    def __init__(self, obs_dim: int, encoder_dim: int = 64, hidden: int = 128):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, encoder_dim),
            nn.ReLU(),
        )
        self.v = nn.Sequential(
            nn.Linear(encoder_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.constant_(m.bias, 0.0)

        last = self.v[-1]
        if isinstance(last, nn.Linear):
            nn.init.orthogonal_(last.weight, gain=1.0)
            nn.init.constant_(last.bias, 0.0)

    def forward(self, obs: torch.Tensor):
        z = self.encoder(obs)
        value = self.v(z).squeeze(-1)
        return value