
import torch
import torch.nn as nn
import torch.nn.functional as F


class M2ConditionalObjective(nn.Module):
    """Noise prediction, speaker reconstruction, and image ranking losses."""

    def __init__(
        self,
        lambda_cos: float = 0.1,
        lambda_rank: float = 1.0,
        lambda_recon: float = 0.1,
        ranking_margin: float = 0.02,
        rank_t_min: int = 400,
        rank_t_max: int = 850,
        cos_t_max: int = 700,
    ):
        super().__init__()

        if any(
            weight < 0
            for weight in (lambda_cos, lambda_rank, lambda_recon)
        ):
            raise ValueError("Loss weights must be nonnegative.")

        if ranking_margin < 0:
            raise ValueError("Ranking margin must be nonnegative.")

        if rank_t_min < 0 or rank_t_max < rank_t_min:
            raise ValueError("Invalid ranking timestep range.")

        if cos_t_max < 0:
            raise ValueError("cos_t_max must be nonnegative.")

        self.lambda_cos = lambda_cos
        self.lambda_rank = lambda_rank
        self.lambda_recon = lambda_recon

        self.ranking_margin = ranking_margin
        self.rank_t_min = rank_t_min
        self.rank_t_max = rank_t_max
        self.cos_t_max = cos_t_max

    def forward(
        self,
        model: nn.Module,
        diffusion: nn.Module,
        speaker_embedding: torch.Tensor,
        image_embedding: torch.Tensor,
        character_ids: list[str],
    ) -> dict[str, torch.Tensor]:
        """Compute conditional diffusion training losses."""

        batch_size = speaker_embedding.shape[0]

        if len(character_ids) != batch_size:
            raise ValueError(
                "Character ID count does not match batch size."
            )

        x_0 = diffusion.normalize_speaker(
            speaker_embedding.float()
        )
        images = image_embedding.float()

        # Sample diffusion timesteps and Gaussian noise.
        timesteps = torch.randint(
            low=0,
            high=diffusion.num_timesteps,
            size=(batch_size,),
            device=x_0.device,
        )

        x_t, target_noise = diffusion.q_sample(
            x_0=x_0,
            timesteps=timesteps,
        )

        # Predict noise using image conditioning.
        predicted_noise = model(
            x_t=x_t,
            timesteps=timesteps,
            image_embedding=images,
        )

        # Standard DDPM noise prediction loss.
        noise_loss = F.mse_loss(
            predicted_noise,
            target_noise,
        )

        # Extract diffusion coefficients.
        alpha_bar = diffusion._extract(
            diffusion.alphas_cumprod,
            timesteps,
            x_0,
        )

        sqrt_alpha_bar = diffusion._extract(
            diffusion.sqrt_alphas_cumprod,
            timesteps,
            x_0,
        )

        sqrt_one_minus_alpha_bar = diffusion._extract(
            diffusion.sqrt_one_minus_alphas_cumprod,
            timesteps,
            x_0,
        )

        # Reconstruct the clean speaker embedding in diffusion space.
        predicted_x_0 = (
            x_t - sqrt_one_minus_alpha_bar * predicted_noise
        ) / sqrt_alpha_bar.clamp_min(1e-6)

        # SNR-weighted reconstruction loss.
        snr = alpha_bar / (1.0 - alpha_bar).clamp_min(1e-8)
        reconstruction_weights = snr.clamp(max=1.0)

        reconstruction_error = (
            predicted_x_0 - x_0
        ).square().mean(dim=-1)

        reconstruction_loss = (
            reconstruction_weights.squeeze(-1)
            * reconstruction_error
        ).mean()

        # Directional alignment between reconstructed and real speakers.
        cosine_per_sample = (
            1.0
            - F.cosine_similarity(
                predicted_x_0,
                x_0,
                dim=-1,
                eps=1e-8,
            )
        )

        cos_mask = timesteps <= self.cos_t_max

        if cos_mask.any():
            cosine_loss = cosine_per_sample[cos_mask].mean()
        else:
            cosine_loss = noise_loss.new_zeros(())

        # Compare correct and shuffled image conditions.
        ranking_loss = noise_loss.new_zeros(())
        ranking_gap = noise_loss.new_zeros(())
        valid_pairs = 0

        if self.lambda_rank > 0 and batch_size > 1:
            rank_high = min(
                self.rank_t_max,
                diffusion.num_timesteps - 1,
            )
            rank_low = min(
                self.rank_t_min,
                rank_high,
            )

            rank_t = torch.randint(
                low=rank_low,
                high=rank_high + 1,
                size=(batch_size,),
                device=x_0.device,
            )

            rank_x_t, rank_noise = diffusion.q_sample(
                x_0=x_0,
                timesteps=rank_t,
            )

            shuffled_images = torch.roll(
                images,
                shifts=1,
                dims=0,
            )

            shifted_ids = (
                character_ids[-1:] + character_ids[:-1]
            )

            valid_mask = torch.tensor(
                [
                    current != shuffled
                    for current, shuffled in zip(
                        character_ids,
                        shifted_ids,
                    )
                ],
                device=x_0.device,
                dtype=torch.bool,
            )

            valid_pairs = int(valid_mask.sum().item())

            if valid_pairs > 0:
                no_drop_mask = torch.zeros(
                    batch_size,
                    device=x_0.device,
                    dtype=torch.bool,
                )

                correct_prediction = model(
                    x_t=rank_x_t,
                    timesteps=rank_t,
                    image_embedding=images,
                    cond_drop_mask=no_drop_mask,
                )

                shuffled_prediction = model(
                    x_t=rank_x_t,
                    timesteps=rank_t,
                    image_embedding=shuffled_images,
                    cond_drop_mask=no_drop_mask,
                )

                correct_error = (
                    correct_prediction - rank_noise
                ).square().mean(dim=-1)

                shuffled_error = (
                    shuffled_prediction - rank_noise
                ).square().mean(dim=-1)

                ranking_loss = F.relu(
                    self.ranking_margin
                    + correct_error[valid_mask]
                    - shuffled_error[valid_mask]
                ).mean()

                ranking_gap = (
                    shuffled_error[valid_mask]
                    - correct_error[valid_mask]
                ).mean()

        # Combine all training objectives.
        total_loss = (
            noise_loss
            + self.lambda_recon * reconstruction_loss
            + self.lambda_cos * cosine_loss
            + self.lambda_rank * ranking_loss
        )

        return {
            "total": total_loss,
            "noise": noise_loss,
            "reconstruction": reconstruction_loss,
            "cosine": cosine_loss,
            "ranking": ranking_loss,
            "ranking_gap": ranking_gap.detach(),
            "valid_pairs": torch.tensor(
                valid_pairs,
                device=x_0.device,
            ),
        }
