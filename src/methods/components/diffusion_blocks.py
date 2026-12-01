
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimestepEmbedding(nn.Module):
    """Encode diffusion timesteps with sinusoidal features."""

    def __init__(self, dim: int, max_period: float = 10000.0):
        super().__init__()

        if dim < 2:
            raise ValueError("Timestep embedding dimension must be >= 2.")

        self.dim = dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timesteps: (B,)

        Returns:
            embeddings: (B, dim)
        """
        if timesteps.ndim != 1:
            raise ValueError("Timesteps must have shape (B,).")

        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(self.max_period)
            * torch.arange(
                half_dim,
                device=timesteps.device,
                dtype=torch.float32,
            )
            / half_dim
        )

        angles = timesteps.float()[:, None] * frequencies[None, :]

        embeddings = torch.cat(
            [torch.cos(angles), torch.sin(angles)],
            dim=-1,
        )

        if self.dim % 2:
            embeddings = F.pad(embeddings, (0, 1))

        return embeddings


class FiLMResidualBlock(nn.Module):
    """Residual MLP block conditioned through feature-wise modulation."""

    def __init__(
        self,
        hidden_dim: int,
        condition_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.norm = nn.LayerNorm(hidden_dim)

        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(condition_dim, hidden_dim * 2),
        )

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Start with identity feature modulation.
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, hidden_dim)
            condition: (B, condition_dim)

        Returns:
            output: (B, hidden_dim)
        """
        scale, shift = self.modulation(condition).chunk(2, dim=-1)

        h = self.norm(x)
        h = h * (1.0 + scale) + shift
        h = self.mlp(h)

        return (x + h) / math.sqrt(2.0)
