"""A small camera/proprioception/instruction BC baseline, not a foundation VLA."""

import torch
from torch import nn


class GoalBC(nn.Module):
    def __init__(self, *, state_dim, action_dim, vocab_size, image_shape):
        super().__init__()
        if not 1 <= state_dim <= 512 or not 1 <= action_dim <= 128 or not 2 <= vocab_size <= 8192:
            raise ValueError("Unsupported model dimensions")
        if (
            len(image_shape) != 3
            or image_shape[0] != 3
            or any(not 32 <= v <= 256 for v in image_shape[1:])
        ):
            raise ValueError("Use three-channel RGB cameras between 32 and 256 pixels")
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
        )
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.film = nn.Linear(32, 128)
        self.attention = nn.Conv2d(64, 16, 1)
        height, width = (image_shape[1] + 3) // 4, (image_shape[2] + 3) // 4
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height), torch.linspace(-1, 1, width), indexing="ij"
        )
        self.register_buffer("grid", torch.stack([x.flatten(), y.flatten()], dim=-1))
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))
        self.register_buffer("action_center", torch.zeros(action_dim))
        self.register_buffer("action_scale", torch.ones(action_dim))
        self.actor = nn.Sequential(
            nn.Linear(32 + state_dim + 32, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Tanh(),
        )

    def forward(self, rgb, state, tokens):
        features = self.encoder(rgb.float() / 255.0)
        mask = (tokens != 0).unsqueeze(-1)
        language = (self.embedding(tokens) * mask).sum(1) / mask.sum(1).clamp(min=1)
        scale, bias = self.film(language).chunk(2, dim=-1)
        features = torch.relu(features * (1 + scale[:, :, None, None]) + bias[:, :, None, None])
        attention = (self.attention(features).flatten(2) * 10).softmax(-1)
        visual = (attention @ self.grid).flatten(1)
        proprio = (state - self.state_mean) / self.state_std
        normalized = self.actor(torch.cat([visual, proprio, language], dim=-1))
        return normalized * self.action_scale + self.action_center
