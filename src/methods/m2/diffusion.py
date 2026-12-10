
import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianDiffusion(nn.Module):
    """DDPM forward process, training objective, and reverse sampling."""

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        speaker_scale: float = 1.0,
        speaker_dim: int = 2048,
    ):
        super().__init__()

        if num_timesteps < 2:
            raise ValueError("num_timesteps must be >= 2.")

        if not 0 < beta_start <= beta_end < 1:
            raise ValueError("Require 0 < beta_start <= beta_end < 1.")

        if speaker_scale <= 0:
            raise ValueError("speaker_scale must be positive.")

        if speaker_dim < 1:
            raise ValueError("speaker_dim must be positive.")

        self.num_timesteps = num_timesteps
        self.speaker_dim = speaker_dim

        # Convert raw speaker embeddings into diffusion space.
        self.register_buffer(
            "speaker_scale",
            torch.tensor(float(speaker_scale), dtype=torch.float32),
        )

        # The zero mean preserves the behavior of older M2 models.
        # V3-C will replace it with the training-set mean vector.
        self.register_buffer(
            "speaker_mean",
            torch.zeros(speaker_dim, dtype=torch.float32),
        )

        betas = torch.linspace(
            beta_start,
            beta_end,
            num_timesteps,
            dtype=torch.float32,
        )

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        alphas_cumprod_prev = torch.cat(
            [
                torch.ones(1, dtype=torch.float32),
                alphas_cumprod[:-1],
            ]
        )

        posterior_variance = (
            betas
            * (1.0 - alphas_cumprod_prev)
            / (1.0 - alphas_cumprod)
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer(
            "alphas_cumprod",
            alphas_cumprod,
        )
        self.register_buffer(
            "alphas_cumprod_prev",
            alphas_cumprod_prev,
        )
        self.register_buffer(
            "sqrt_alphas_cumprod",
            torch.sqrt(alphas_cumprod),
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            torch.sqrt(1.0 - alphas_cumprod),
        )
        self.register_buffer(
            "posterior_variance",
            posterior_variance,
        )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Support older checkpoints without a speaker mean buffer."""
        mean_key = prefix + "speaker_mean"

        if mean_key not in state_dict:
            state_dict[mean_key] = torch.zeros_like(self.speaker_mean)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @torch.no_grad()
    def set_speaker_statistics(
        self,
        mean_vector: torch.Tensor,
        scale: float,
    ) -> None:
        """Set speaker normalization statistics from training data."""
        mean_vector = torch.as_tensor(
            mean_vector,
            dtype=self.speaker_mean.dtype,
            device=self.speaker_mean.device,
        )

        if mean_vector.shape != (self.speaker_dim,):
            raise ValueError(
                f"Expected speaker mean shape ({self.speaker_dim},), "
                f"got {tuple(mean_vector.shape)}."
            )

        if not torch.isfinite(mean_vector).all():
            raise ValueError("Speaker mean contains non-finite values.")

        scale = float(scale)

        if not 0 < scale < float("inf"):
            raise ValueError("Speaker scale must be finite and positive.")

        self.speaker_mean.copy_(mean_vector)
        self.speaker_scale.fill_(scale)

    @staticmethod
    def _extract(
        values: torch.Tensor,
        timesteps: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Gather timestep coefficients and broadcast over feature dims."""
        if timesteps.ndim != 1:
            raise ValueError("timesteps must have shape (B,).")

        if timesteps.shape[0] != target.shape[0]:
            raise ValueError("Batch size mismatch.")

        extracted = values[timesteps.long()]

        return extracted.reshape(
            target.shape[0],
            *([1] * (target.ndim - 1)),
        )

    def normalize_speaker(
        self,
        speaker_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Mean-center and scale raw Qwen speaker embeddings."""
        return (
            speaker_embedding - self.speaker_mean
        ) / self.speaker_scale

    def denormalize_speaker(
        self,
        speaker_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Restore the original Qwen speaker embedding representation."""
        return (
            speaker_embedding * self.speaker_scale
            + self.speaker_mean
        )

    def q_sample(
        self,
        x_0: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample q(x_t | x_0) using its closed-form reparameterization."""
        if noise is None:
            noise = torch.randn_like(x_0)

        if noise.shape != x_0.shape:
            raise ValueError("noise and x_0 must have the same shape.")

        sqrt_alpha_bar = self._extract(
            self.sqrt_alphas_cumprod,
            timesteps,
            x_0,
        )

        sqrt_one_minus_alpha_bar = self._extract(
            self.sqrt_one_minus_alphas_cumprod,
            timesteps,
            x_0,
        )

        x_t = (
            sqrt_alpha_bar * x_0
            + sqrt_one_minus_alpha_bar * noise
        )

        return x_t, noise

    def training_loss(
        self,
        model: nn.Module,
        speaker_embedding: torch.Tensor,
        image_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the DDPM epsilon-prediction MSE objective."""
        batch_size = speaker_embedding.shape[0]

        if image_embedding.shape[0] != batch_size:
            raise ValueError("Image and speaker batch sizes must match.")

        x_0 = self.normalize_speaker(
            speaker_embedding.float()
        )

        timesteps = torch.randint(
            low=0,
            high=self.num_timesteps,
            size=(batch_size,),
            device=x_0.device,
        )

        x_t, target_noise = self.q_sample(
            x_0,
            timesteps,
        )

        predicted_noise = model(
            x_t=x_t,
            timesteps=timesteps,
            image_embedding=image_embedding.float(),
        )

        return F.mse_loss(
            predicted_noise,
            target_noise,
        )

    def p_mean_variance(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        image_embedding: torch.Tensor,
        cfg_scale: float = 1.0,
        x0_max_norm: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute the mean and variance of p_theta(x_{t-1} | x_t, c)."""
        if cfg_scale < 0:
            raise ValueError("cfg_scale must be nonnegative.")

        if x0_max_norm is not None and x0_max_norm <= 0:
            raise ValueError("x0_max_norm must be positive.")

        predicted_noise = model(
            x_t=x_t,
            timesteps=timesteps,
            image_embedding=image_embedding,
        )

        if cfg_scale != 1.0:
            unconditional_noise = model(
                x_t=x_t,
                timesteps=timesteps,
                image_embedding=image_embedding,
                force_unconditional=True,
            )

            predicted_noise = (
                unconditional_noise
                + cfg_scale
                * (predicted_noise - unconditional_noise)
            )

        if timesteps[0].item() % 100 == 0:
            noise_norm = (
                predicted_noise.float()
                .norm(dim=-1)
                .mean()
                .item()
            )
            x_norm = (
                x_t.float()
                .norm(dim=-1)
                .mean()
                .item()
            )

            print(
                f"t={timesteps[0].item():04d} | "
                f"x_norm={x_norm:.4f} | "
                f"pred_noise_norm={noise_norm:.4f}"
            )

        beta_t = self._extract(
            self.betas,
            timesteps,
            x_t,
        )

        alpha_t = self._extract(
            self.alphas,
            timesteps,
            x_t,
        )

        alpha_bar_t = self._extract(
            self.alphas_cumprod,
            timesteps,
            x_t,
        )

        predicted_x0 = (
            x_t
            - torch.sqrt(1.0 - alpha_bar_t) * predicted_noise
        ) / torch.sqrt(alpha_bar_t)

        if x0_max_norm is not None:
            predicted_norm = predicted_x0.norm(
                dim=-1,
                keepdim=True,
            ).clamp_min(1e-8)

            clip_scale = (
                x0_max_norm / predicted_norm
            ).clamp(max=1.0)

            predicted_x0 = predicted_x0 * clip_scale

        alpha_bar_prev_t = self._extract(
            self.alphas_cumprod_prev,
            timesteps,
            x_t,
        )

        mean = (
            beta_t
            * torch.sqrt(alpha_bar_prev_t)
            / (1.0 - alpha_bar_t)
            * predicted_x0
            + torch.sqrt(alpha_t)
            * (1.0 - alpha_bar_prev_t)
            / (1.0 - alpha_bar_t)
            * x_t
        )

        variance = self._extract(
            self.posterior_variance,
            timesteps,
            x_t,
        )

        return mean, variance

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        image_embedding: torch.Tensor,
        cfg_scale: float = 1.0,
        x0_max_norm: float | None = None,
    ) -> torch.Tensor:
        """Sample one reverse DDPM transition."""
        mean, variance = self.p_mean_variance(
            model=model,
            x_t=x_t,
            timesteps=timesteps,
            image_embedding=image_embedding,
            cfg_scale=cfg_scale,
            x0_max_norm=x0_max_norm,
        )

        noise = torch.randn_like(x_t)

        # No extra noise is added at the final reverse step.
        nonzero_mask = (timesteps > 0).reshape(
            x_t.shape[0],
            *([1] * (x_t.ndim - 1)),
        )

        return (
            mean
            + nonzero_mask
            * torch.sqrt(variance.clamp(min=0.0))
            * noise
        )

    @torch.inference_mode()
    def sample(
        self,
        model: nn.Module,
        image_embedding: torch.Tensor,
        cfg_scale: float = 1.0,
        x0_max_norm: float | None = None,
    ) -> torch.Tensor:
        """Generate raw-scale Qwen speaker embeddings from Gaussian noise."""
        if image_embedding.ndim != 2:
            raise ValueError(
                "image_embedding must have shape (B, image_dim)."
            )

        if image_embedding.shape[1] != model.image_dim:
            raise ValueError("Unexpected image embedding dimension.")

        if model.speaker_dim != self.speaker_dim:
            raise ValueError("Model and diffusion speaker dims differ.")

        device = next(model.parameters()).device

        image_embedding = image_embedding.to(
            device=device,
            dtype=torch.float32,
        )

        batch_size = image_embedding.shape[0]

        x_t = torch.randn(
            batch_size,
            model.speaker_dim,
            device=device,
            dtype=torch.float32,
        )

        was_training = model.training
        model.eval()

        try:
            for t in reversed(range(self.num_timesteps)):
                timesteps = torch.full(
                    (batch_size,),
                    t,
                    device=device,
                    dtype=torch.long,
                )

                x_t = self.p_sample(
                    model=model,
                    x_t=x_t,
                    timesteps=timesteps,
                    image_embedding=image_embedding,
                    cfg_scale=cfg_scale,
                    x0_max_norm=x0_max_norm,
                )

                if t % 100 == 0 or t == self.num_timesteps - 1:
                    diffusion_norm = (
                        x_t.float()
                        .norm(dim=-1)
                        .mean()
                        .item()
                    )

                    raw_embedding = self.denormalize_speaker(x_t)

                    raw_norm = (
                        raw_embedding.float()
                        .norm(dim=-1)
                        .mean()
                        .item()
                    )

                    print(
                        f"t={t:04d} | "
                        f"diffusion_norm={diffusion_norm:.4f} | "
                        f"raw_norm={raw_norm:.4f}"
                    )

        finally:
            model.train(was_training)

        return self.denormalize_speaker(x_t)

    @torch.inference_mode()
    def evaluate_noise_by_timestep(
        self,
        model: nn.Module,
        speaker_embedding: torch.Tensor,
        image_embedding: torch.Tensor,
        timesteps_to_test: list[int] | None = None,
        repeats: int = 5,
    ) -> dict[int, dict[str, float]]:
        """Evaluate epsilon prediction on true forward diffusion samples."""
        if timesteps_to_test is None:
            timesteps_to_test = [
                0, 10, 50, 100, 200, 300,
                400, 500, 600, 700, 800, 900, 999,
            ]

        if repeats < 1:
            raise ValueError("repeats must be positive.")

        device = next(model.parameters()).device

        speaker_embedding = speaker_embedding.to(
            device=device,
            dtype=torch.float32,
        )

        image_embedding = image_embedding.to(
            device=device,
            dtype=torch.float32,
        )

        x_0 = self.normalize_speaker(speaker_embedding)

        results = {}
        was_training = model.training
        model.eval()

        try:
            for t in timesteps_to_test:
                if not 0 <= t < self.num_timesteps:
                    raise ValueError(f"Invalid timestep: {t}")

                total_mse = 0.0
                total_zero_mse = 0.0
                total_pred_norm = 0.0
                total_target_norm = 0.0
                total_x0_cosine = 0.0

                for _ in range(repeats):
                    timesteps = torch.full(
                        (x_0.shape[0],),
                        t,
                        device=device,
                        dtype=torch.long,
                    )

                    x_t, target_noise = self.q_sample(
                        x_0=x_0,
                        timesteps=timesteps,
                    )

                    predicted_noise = model(
                        x_t=x_t,
                        timesteps=timesteps,
                        image_embedding=image_embedding,
                    )

                    mse = F.mse_loss(
                        predicted_noise,
                        target_noise,
                    )

                    zero_mse = target_noise.square().mean()

                    predicted_x0 = (
                        x_t
                        - self._extract(
                            self.sqrt_one_minus_alphas_cumprod,
                            timesteps,
                            x_t,
                        ) * predicted_noise
                    ) / self._extract(
                        self.sqrt_alphas_cumprod,
                        timesteps,
                        x_t,
                    )

                    x0_cosine = F.cosine_similarity(
                        predicted_x0,
                        x_0,
                        dim=-1,
                    ).mean()

                    total_mse += mse.item()
                    total_zero_mse += zero_mse.item()

                    total_pred_norm += (
                        predicted_noise.norm(dim=-1).mean().item()
                    )

                    total_target_norm += (
                        target_noise.norm(dim=-1).mean().item()
                    )

                    total_x0_cosine += x0_cosine.item()

                results[t] = {
                    "noise_mse": total_mse / repeats,
                    "zero_mse": total_zero_mse / repeats,
                    "pred_noise_norm": total_pred_norm / repeats,
                    "target_noise_norm": total_target_norm / repeats,
                    "x0_cosine": total_x0_cosine / repeats,
                }

        finally:
            model.train(was_training)

        return results
