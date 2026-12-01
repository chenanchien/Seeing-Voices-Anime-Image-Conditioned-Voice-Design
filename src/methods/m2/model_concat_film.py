
"""Early-concatenation and FiLM conditional diffusion denoiser."""

import math

import torch
import torch.nn as nn

from src.methods.components.diffusion_blocks import FiLMResidualBlock


class SinusoidalTimestepEmbedding(nn.Module):
    """Encode diffusion timesteps with sinusoidal embeddings."""

    def __init__(self, embedding_dim: int):
        super().__init__()

        if embedding_dim < 2:
            raise ValueError(
                "embedding_dim must be at least 2."
            )

        self.embedding_dim = embedding_dim

    def forward(
        self,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Return timestep embeddings of shape (B, embedding_dim)."""
        if timesteps.ndim != 1:
            raise ValueError(
                "timesteps must have shape (B,)."
            )

        half_dim = self.embedding_dim // 2

        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half_dim,
                device=timesteps.device,
                dtype=torch.float32,
            )
            / max(half_dim - 1, 1)
        )

        angles = (
            timesteps.float().unsqueeze(-1)
            * frequencies.unsqueeze(0)
        )

        embeddings = torch.cat(
            [
                torch.sin(angles),
                torch.cos(angles),
            ],
            dim=-1,
        )

        if self.embedding_dim % 2 != 0:
            embeddings = torch.nn.functional.pad(
                embeddings,
                (0, 1),
            )

        return embeddings


class M2DenoiserConcatFiLM(nn.Module):
    """
    Conditional DDPM denoiser using early concatenation and FiLM.

    Architecture:
        1. Concatenate noisy speaker and image embeddings.
        2. Project concatenated features into hidden space.
        3. Encode timestep and image conditioning.
        4. Apply FiLM residual blocks.
        5. Predict Gaussian noise.

    The image condition enters through two paths:
        - Early concatenation with x_t.
        - FiLM modulation in each residual block.

    Both paths share the same condition dropout mask.
    """

    def __init__(
        self,
        speaker_dim: int = 2048,
        image_dim: int = 768,
        hidden_dim: int = 1024,
        num_blocks: int = 4,
        time_embedding_dim: int = 256,
        dropout: float = 0.1,
        condition_dropout: float = 0.1,
    ):
        super().__init__()

        if speaker_dim < 1:
            raise ValueError(
                "speaker_dim must be positive."
            )

        if image_dim < 1:
            raise ValueError(
                "image_dim must be positive."
            )

        if hidden_dim < 1:
            raise ValueError(
                "hidden_dim must be positive."
            )

        if num_blocks < 1:
            raise ValueError(
                "num_blocks must be positive."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropout must be in [0, 1)."
            )

        if not 0.0 <= condition_dropout <= 1.0:
            raise ValueError(
                "condition_dropout must be in [0, 1]."
            )

        self.speaker_dim = speaker_dim
        self.image_dim = image_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.condition_dropout = condition_dropout

        # Early concatenation: [noisy speaker, image condition].
        self.input_proj = nn.Linear(
            speaker_dim + image_dim,
            hidden_dim,
        )

        # Encode diffusion timesteps.
        self.time_embedding = nn.Sequential(
            SinusoidalTimestepEmbedding(
                time_embedding_dim
            ),
            nn.Linear(
                time_embedding_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
        )

        # Learnable null condition for classifier-free guidance.
        self.null_image_embedding = nn.Parameter(
            torch.zeros(image_dim)
        )

        # Project the image condition into FiLM condition space.
        self.image_projection = nn.Sequential(
            nn.LayerNorm(image_dim),
            nn.Linear(
                image_dim,
                hidden_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
        )

        # Reuse the original FiLM residual architecture.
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

        # Preserve the original V4 output head.
        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(
                hidden_dim,
                speaker_dim,
            ),
        )

        # Initialize noise prediction near zero.
        nn.init.zeros_(
            self.output_head[-1].weight
        )
        nn.init.zeros_(
            self.output_head[-1].bias
        )

    def _apply_condition_dropout(
        self,
        image_embedding: torch.Tensor,
        cond_drop_mask: torch.Tensor | None = None,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        """
        Apply classifier-free condition dropout.

        The returned condition is shared by early concatenation
        and FiLM to prevent conditioning information leakage.
        """
        batch_size = image_embedding.shape[0]

        if force_unconditional:
            drop_mask = torch.ones(
                batch_size,
                device=image_embedding.device,
                dtype=torch.bool,
            )

        elif cond_drop_mask is not None:
            if cond_drop_mask.shape not in (
                (batch_size,),
                (batch_size, 1),
            ):
                raise ValueError(
                    "cond_drop_mask must have shape "
                    "(B,) or (B, 1)."
                )

            drop_mask = cond_drop_mask.reshape(
                batch_size
            ).to(
                device=image_embedding.device,
                dtype=torch.bool,
            )

        elif self.training and self.condition_dropout > 0:
            drop_mask = (
                torch.rand(
                    batch_size,
                    device=image_embedding.device,
                )
                < self.condition_dropout
            )

        else:
            return image_embedding

        null_condition = (
            self.null_image_embedding
            .to(dtype=image_embedding.dtype)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

        return torch.where(
            drop_mask.unsqueeze(-1),
            null_condition,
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
        Predict Gaussian noise for a conditional diffusion step.

        Args:
            x_t:
                Noisy speaker embeddings with shape (B, speaker_dim).
            timesteps:
                Diffusion timesteps with shape (B,).
            image_embedding:
                Image embeddings with shape (B, image_dim).
            cond_drop_mask:
                Optional boolean mask indicating dropped conditions.
            force_unconditional:
                Replace every image condition with the null embedding.

        Returns:
            Predicted noise with shape (B, speaker_dim).
        """
        if x_t.ndim != 2:
            raise ValueError(
                "x_t must have shape (B, speaker_dim)."
            )

        if image_embedding.ndim != 2:
            raise ValueError(
                "image_embedding must have shape (B, image_dim)."
            )

        if timesteps.ndim != 1:
            raise ValueError(
                "timesteps must have shape (B,)."
            )

        batch_size = x_t.shape[0]

        if x_t.shape[1] != self.speaker_dim:
            raise ValueError(
                f"Expected speaker_dim={self.speaker_dim}, "
                f"got {x_t.shape[1]}."
            )

        if image_embedding.shape != (
            batch_size,
            self.image_dim,
        ):
            raise ValueError(
                f"Expected image embedding shape "
                f"({batch_size}, {self.image_dim}), "
                f"got {tuple(image_embedding.shape)}."
            )

        if timesteps.shape[0] != batch_size:
            raise ValueError(
                "Timestep batch size mismatch."
            )

        image_embedding = image_embedding.to(
            device=x_t.device,
            dtype=x_t.dtype,
        )

        timesteps = timesteps.to(
            device=x_t.device,
            dtype=torch.long,
        )

        # Apply one shared dropout mask to both condition paths.
        effective_image = self._apply_condition_dropout(
            image_embedding=image_embedding,
            cond_drop_mask=cond_drop_mask,
            force_unconditional=force_unconditional,
        )

        # Path 1: early concatenation.
        joint_input = torch.cat(
            [
                x_t,
                effective_image,
            ],
            dim=-1,
        )

        h = self.input_proj(joint_input)

        # Path 2: timestep and image FiLM conditioning.
        time_condition = self.time_embedding(
            timesteps
        )

        image_condition = self.image_projection(
            effective_image
        )

        condition = (
            time_condition + image_condition
        )

        # Apply all FiLM residual blocks.
        for block in self.blocks:
            h = block(
                h,
                condition,
            )

        # Predict Gaussian noise.
        predicted_noise = self.output_head(h)

        return predicted_noise
