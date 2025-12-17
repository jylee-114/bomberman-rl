# agent_code/ppo_agent/ppo_model.py
from __future__ import annotations

from typing import Dict, Any, Tuple, List
import numpy as np
import torch
import torch.nn as nn

ACTIONS: List[str] = ['LEFT', 'RIGHT', 'UP', 'DOWN', 'WAIT', 'BOMB']


def state_to_tensor(game_state: Dict[str, Any], device: torch.device) -> torch.Tensor:
    """
    (1, C=9, 17, 17) tensor

    Channels:
      0 walls, 1 crates, 2 free
      3 explosion_map (normalized)
      4 bomb_pos, 5 bomb_timer (normalized)
      6 coins
      7 self_pos
      8 others_pos
    """
    if game_state is None:
        return torch.zeros((1, 9, 17, 17), dtype=torch.float32, device=device)

    field = game_state["field"]               # (17,17) -1 wall, 0 free, 1 crate
    explosion = game_state["explosion_map"]   # (17,17) timers
    bombs = game_state["bombs"]               # [((x,y), t), ...]
    coins = game_state["coins"]               # [(x,y), ...]
    self_state = game_state["self"]           # (name, score, bombs_left, (x,y))
    others = game_state["others"]             # [(name, score, bombs_left, (x,y)), ...]

    walls = (field == -1).astype(np.float32)
    crates = (field == 1).astype(np.float32)
    free = (field == 0).astype(np.float32)

    exp = explosion.astype(np.float32)
    exp = np.clip(exp, 0.0, 10.0) / 10.0

    bomb_pos = np.zeros_like(field, dtype=np.float32)
    bomb_timer = np.zeros_like(field, dtype=np.float32)
    for (bx, by), t in bombs:
        if 0 <= bx < 17 and 0 <= by < 17:
            bomb_pos[bx, by] = 1.0
            bomb_timer[bx, by] = float(t) / 10.0

    coin_map = np.zeros_like(field, dtype=np.float32)
    for (cx, cy) in coins:
        if 0 <= cx < 17 and 0 <= cy < 17:
            coin_map[cx, cy] = 1.0

    self_map = np.zeros_like(field, dtype=np.float32)
    _, _, _, (sx, sy) = self_state
    if 0 <= sx < 17 and 0 <= sy < 17:
        self_map[sx, sy] = 1.0

    others_map = np.zeros_like(field, dtype=np.float32)
    for (_, _, _, (ox, oy)) in others:
        if 0 <= ox < 17 and 0 <= oy < 17:
            others_map[ox, oy] = 1.0

    stacked = np.stack(
        [walls, crates, free, exp, bomb_pos, bomb_timer, coin_map, self_map, others_map],
        axis=0
    )

    x = torch.tensor(stacked, dtype=torch.float32, device=device).unsqueeze(0)
    return x


class PPOActorCritic(nn.Module):
    def __init__(self, in_channels: int = 9, n_actions: int = 6, hidden_dim: int = 512):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 17 * 17, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.policy_head = nn.Linear(hidden_dim, n_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.constant_(self.policy_head.bias, 0.0)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        nn.init.constant_(self.value_head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.conv(x)
        h = self.fc(z)
        logits = self.policy_head(h)
        value = self.value_head(h)
        return logits, value
