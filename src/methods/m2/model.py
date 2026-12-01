
import torch
import torch.nn as nn

from src.methods.components.diffusion_blocks import (
    FiLMResidualBlock,
    SinusoidalTimestepEmbedding,
)


class M2Denoiser(nn.Module):
    """Conditional noise predictor for Qwen speaker embedding diffusion."""

    def __init__(
        self,
        speaker_dim: int = 2048,
        image_dim: int = 768,
        hidden_dim: int = 1024,
        time_dim: int = 256,
        num_blocks: int = 4,
        dropout: float = 0.1,
        cond_dropout: float = 0.1,
    ):
        super().__init__()

        if not 0.0 <= cond_dropout <= 1.0:
            raise ValueError("cond_dropout must be in [0, 1].")

        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1.")

        self.speaker_dim = speaker_dim
        self.image_dim = image_dim
        self.cond_dropout = cond_dropout

        # Project the noisy speaker embedding to the hidden dimension.
        self.input_proj = nn.Linear(speaker_dim, hidden_dim)

        # Encode diffusion timesteps.
        self.time_embedding = nn.Sequential(
            SinusoidalTimestepEmbedding(time_dim),
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # A learned null condition supports classifier-free guidance.
        self.null_image_embedding = nn.Parameter(
            torch.zeros(image_dim)
        )

        # Map CLIP image embeddings to the conditioning space.
        self.image_projection = nn.Sequential(
            nn.LayerNorm(image_dim),
            nn.Linear(image_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Conditioned residual denoising blocks.
        self.blocks = nn.ModuleList(
            [
                FiLMResidualBlock(
                    hidden_dim=hidden_dim,
                    condition_dim=hidden_dim,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )

        # Predict noise with the same dimension as the speaker embedding.
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, speaker_dim),
        )

        # Start with zero noise predictions for stable initialization.
        nn.init.zeros_(self.output_head[-1].weight)
        nn.init.zeros_(self.output_head[-1].bias)

    def _apply_condition_dropout(
        self,
        image_embedding: torch.Tensor,
        cond_drop_mask: torch.Tensor | None,
        force_unconditional: bool,
    ) -> torch.Tensor:
        """Replace selected image conditions with a learned null embedding."""
        batch_size = image_embedding.shape[0]

        if force_unconditional:
            drop_mask = torch.ones(
                batch_size,
                device=image_embedding.device,
                dtype=torch.bool,
            )

        elif cond_drop_mask is not None:
            if cond_drop_mask.shape != (batch_size,):
                raise ValueError(
                    "cond_drop_mask must have shape (B,)."
                )

            drop_mask = cond_drop_mask.to(
                device=image_embedding.device,
                dtype=torch.bool,
            )

        elif self.training and self.cond_dropout > 0.0:
            drop_mask = (
                torch.rand(
                    batch_size,
                    device=image_embedding.device,
                )
                < self.cond_dropout
            )

        else:
            drop_mask = torch.zeros(
                batch_size,
                device=image_embedding.device,
                dtype=torch.bool,
            )

        null_embedding = self.null_image_embedding.to(
            dtype=image_embedding.dtype
        ).unsqueeze(0)

        return torch.where(
            drop_mask[:, None],
            null_embedding,
            image_embedding,
        )

    def forward(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        image_embedding: torch.Tensor,
        cond_drop_mask: torch.Tensor | None = None,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        """
        Predict Gaussian noise added to a Qwen speaker embedding.

        Args:
            x_t: Noisy speaker embeddings, (B, speaker_dim).
            timesteps: Diffusion timesteps, (B,).
            image_embedding: CLIP image embeddings, (B, image_dim).
            cond_drop_mask: Optional boolean mask, (B,).
            force_unconditional: Ignore image conditions for CFG.

        Returns:
            Predicted noise, (B, speaker_dim).
        """
        if x_t.ndim != 2 or x_t.shape[1] != self.speaker_dim:
            raise ValueError(
                f"x_t must have shape (B, {self.speaker_dim})."
            )

        batch_size = x_t.shape[0]

        if timesteps.shape != (batch_size,):
            raise ValueError("timesteps must have shape (B,).")

        if image_embedding.shape != (batch_size, self.image_dim):
            raise ValueError(
                f"image_embedding must have shape "
                f"(B, {self.image_dim})."
            )

        image_embedding = self._apply_condition_dropout(
            image_embedding,
            cond_drop_mask,
            force_unconditional,
        )

        h = self.input_proj(x_t)

        time_condition = self.time_embedding(timesteps)
        image_condition = self.image_projection(image_embedding)

        condition = time_condition + image_condition

        for block in self.blocks:
            h = block(h, condition)

        return self.output_head(h)
