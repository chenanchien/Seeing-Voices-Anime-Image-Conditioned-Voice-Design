
import torch
import torch.nn as nn
import torch.nn.functional as F


class M2ConditionalObjectiveV5(nn.Module):
    """
    Image-conditioned DDPM objective with speaker identity alignment.

    Components:
        - Standard DDPM noise prediction loss
        - Optional reconstruction loss
        - Optional clip-level cosine loss
        - Speaker contrastive alignment loss
        - Image-conditioning ranking loss
        - Optional character prototype alignment loss

    Speaker alignment is performed in the mean-centered diffusion space.
    """

    def __init__(
        self,
        lambda_cos: float = 0.1,
        lambda_contrastive: float = 1.0,
        lambda_rank: float = 0.5,
        lambda_recon: float = 0.0,
        lambda_prototype: float = 0.0,
        contrastive_temperature: float = 0.1,
        ranking_margin: float = 0.05,
        rank_t_min: int = 700,
        rank_t_max: int = 950,
        cos_t_max: int = 700,
    ):
        super().__init__()

        weights = (
            lambda_cos,
            lambda_contrastive,
            lambda_rank,
            lambda_recon,
            lambda_prototype,
        )

        if any(weight < 0 for weight in weights):
            raise ValueError(
                "Loss weights must be nonnegative."
            )

        if contrastive_temperature <= 0:
            raise ValueError(
                "Contrastive temperature must be positive."
            )

        if ranking_margin < 0:
            raise ValueError(
                "Ranking margin must be nonnegative."
            )

        if rank_t_min < 0 or rank_t_max < rank_t_min:
            raise ValueError(
                "Invalid ranking timestep range."
            )

        if cos_t_max < 0:
            raise ValueError(
                "cos_t_max must be nonnegative."
            )

        self.lambda_cos = lambda_cos
        self.lambda_contrastive = lambda_contrastive
        self.lambda_rank = lambda_rank
        self.lambda_recon = lambda_recon
        self.lambda_prototype = lambda_prototype

        self.contrastive_temperature = (
            contrastive_temperature
        )
        self.ranking_margin = ranking_margin

        self.rank_t_min = rank_t_min
        self.rank_t_max = rank_t_max
        self.cos_t_max = cos_t_max

    @staticmethod
    def _predict_x0(
        diffusion,
        x_t: torch.Tensor,
        predicted_noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct clean speaker embeddings in diffusion space."""
        sqrt_alpha_bar = diffusion._extract(
            diffusion.sqrt_alphas_cumprod,
            timesteps,
            x_t,
        )

        sqrt_one_minus_alpha_bar = diffusion._extract(
            diffusion.sqrt_one_minus_alphas_cumprod,
            timesteps,
            x_t,
        )

        return (
            x_t
            - sqrt_one_minus_alpha_bar * predicted_noise
        ) / sqrt_alpha_bar.clamp_min(1e-6)

    @staticmethod
    def _normalize_directions(
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Normalize speaker residual directions."""
        return F.normalize(
            embeddings.float(),
            p=2,
            dim=-1,
            eps=1e-8,
        )

    @staticmethod
    def _make_negative_mask(
        character_ids: list[str],
        actor_ids: list[str] | None,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Identify valid contrastive negatives.

        The diagonal is reserved for positive pairs.
        Other samples from the same character or actor are not negatives.
        """
        batch_size = len(character_ids)

        if actor_ids is not None and len(actor_ids) != batch_size:
            raise ValueError(
                "Actor ID count does not match batch size."
            )

        valid = torch.ones(
            batch_size,
            batch_size,
            device=device,
            dtype=torch.bool,
        )

        for i in range(batch_size):
            for j in range(batch_size):
                if i == j:
                    continue

                same_character = (
                    character_ids[i] == character_ids[j]
                )

                same_actor = (
                    actor_ids is not None
                    and actor_ids[i] == actor_ids[j]
                )

                if same_character or same_actor:
                    valid[i, j] = False

        return valid

    def _contrastive_loss(
        self,
        predicted_x0: torch.Tensor,
        target_x0: torch.Tensor,
        character_ids: list[str],
        actor_ids: list[str] | None,
    ) -> torch.Tensor:
        """
        Align predicted speaker directions with their identity targets.

        In-batch negatives from the same character or actor are excluded.
        """
        batch_size = predicted_x0.shape[0]

        if batch_size < 2:
            return predicted_x0.new_zeros(())

        predictions = self._normalize_directions(
            predicted_x0
        )

        targets = self._normalize_directions(
            target_x0
        )

        logits = (
            predictions @ targets.transpose(0, 1)
        ) / self.contrastive_temperature

        valid_mask = self._make_negative_mask(
            character_ids=character_ids,
            actor_ids=actor_ids,
            device=predicted_x0.device,
        )

        # Retain each sample's diagonal positive.
        # Rows without valid negatives do not contribute.
        has_negatives = (
            valid_mask.sum(dim=1) > 1
        )

        if not has_negatives.any():
            return logits.new_zeros(())

        masked_logits = logits.masked_fill(
            ~valid_mask,
            torch.finfo(logits.dtype).min,
        )

        labels = torch.arange(
            batch_size,
            device=logits.device,
        )

        return F.cross_entropy(
            masked_logits[has_negatives],
            labels[has_negatives],
        )

    def forward(
        self,
        model: nn.Module,
        diffusion: nn.Module,
        speaker_embedding: torch.Tensor,
        image_embedding: torch.Tensor,
        character_ids: list[str],
        speaker_prototype: torch.Tensor | None = None,
        actor_ids: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the full M2 V5 training objective."""
        batch_size = speaker_embedding.shape[0]

        if len(character_ids) != batch_size:
            raise ValueError(
                "Character ID count does not match batch size."
            )

        if actor_ids is not None and len(actor_ids) != batch_size:
            raise ValueError(
                "Actor ID count does not match batch size."
            )

        x0 = diffusion.normalize_speaker(
            speaker_embedding.float()
        )

        images = image_embedding.float()

        if speaker_prototype is not None:
            if speaker_prototype.shape != speaker_embedding.shape:
                raise ValueError(
                    "Speaker prototypes must match speaker shape."
                )

            prototype_x0 = diffusion.normalize_speaker(
                speaker_prototype.float()
            )
        else:
            prototype_x0 = None

        if self.lambda_prototype > 0 and prototype_x0 is None:
            raise ValueError(
                "Prototype loss is enabled, but no "
                "speaker_prototype was provided."
            )

        # ---------------------------------------------------------
        # 1. Standard DDPM noise prediction
        # ---------------------------------------------------------
        timesteps = torch.randint(
            low=0,
            high=diffusion.num_timesteps,
            size=(batch_size,),
            device=x0.device,
        )

        x_t, target_noise = diffusion.q_sample(
            x_0=x0,
            timesteps=timesteps,
        )

        predicted_noise = model(
            x_t=x_t,
            timesteps=timesteps,
            image_embedding=images,
        )

        noise_loss = F.mse_loss(
            predicted_noise,
            target_noise,
        )

        predicted_x0 = self._predict_x0(
            diffusion=diffusion,
            x_t=x_t,
            predicted_noise=predicted_noise,
            timesteps=timesteps,
        )

        # ---------------------------------------------------------
        # 2. Optional reconstruction loss
        # ---------------------------------------------------------
        reconstruction_loss = noise_loss.new_zeros(())

        if self.lambda_recon > 0:
            alpha_bar = diffusion._extract(
                diffusion.alphas_cumprod,
                timesteps,
                x0,
            )

            snr = (
                alpha_bar
                / (1.0 - alpha_bar).clamp_min(1e-8)
            )

            reconstruction_weights = snr.clamp(max=1.0)

            per_sample_error = (
                predicted_x0 - x0
            ).square().mean(dim=-1)

            reconstruction_loss = (
                reconstruction_weights.squeeze(-1)
                * per_sample_error
            ).mean()

        # ---------------------------------------------------------
        # 3. Optional clip-level cosine alignment
        # ---------------------------------------------------------
        cosine_loss = noise_loss.new_zeros(())

        if self.lambda_cos > 0:
            cos_mask = timesteps <= self.cos_t_max

            if cos_mask.any():
                cosine_loss = (
                    1.0
                    - F.cosine_similarity(
                        predicted_x0[cos_mask],
                        x0[cos_mask],
                        dim=-1,
                        eps=1e-8,
                    )
                ).mean()

        # ---------------------------------------------------------
        # 4. Image-sensitive identity alignment
        # ---------------------------------------------------------
        contrastive_loss = noise_loss.new_zeros(())
        ranking_loss = noise_loss.new_zeros(())
        ranking_gap = noise_loss.new_zeros(())
        prototype_loss = noise_loss.new_zeros(())

        valid_pairs = 0

        needs_identity_pass = (
            self.lambda_contrastive > 0
            or self.lambda_rank > 0
            or self.lambda_prototype > 0
        )

        if needs_identity_pass:
            rank_high = min(
                self.rank_t_max,
                diffusion.num_timesteps - 1,
            )

            rank_low = min(
                self.rank_t_min,
                rank_high,
            )

            identity_timesteps = torch.randint(
                low=rank_low,
                high=rank_high + 1,
                size=(batch_size,),
                device=x0.device,
            )

            identity_xt, _ = diffusion.q_sample(
                x_0=x0,
                timesteps=identity_timesteps,
            )

            # Disable condition dropout for explicit identity losses.
            no_drop_mask = torch.zeros(
                batch_size,
                device=x0.device,
                dtype=torch.bool,
            )

            correct_prediction = model(
                x_t=identity_xt,
                timesteps=identity_timesteps,
                image_embedding=images,
                cond_drop_mask=no_drop_mask,
            )

            correct_x0 = self._predict_x0(
                diffusion=diffusion,
                x_t=identity_xt,
                predicted_noise=correct_prediction,
                timesteps=identity_timesteps,
            )

            identity_target = (
                prototype_x0
                if prototype_x0 is not None
                else x0
            )

            # -----------------------------------------------------
            # 5. Speaker contrastive alignment
            # -----------------------------------------------------
            if self.lambda_contrastive > 0:
                contrastive_loss = self._contrastive_loss(
                    predicted_x0=correct_x0,
                    target_x0=identity_target,
                    character_ids=character_ids,
                    actor_ids=actor_ids,
                )

            # -----------------------------------------------------
            # 6. Correct-image vs shuffled-image ranking
            # -----------------------------------------------------
            if self.lambda_rank > 0 and batch_size > 1:
                shuffled_images = torch.roll(
                    images,
                    shifts=1,
                    dims=0,
                )

                shifted_ids = (
                    character_ids[-1:]
                    + character_ids[:-1]
                )

                shuffled_prediction = model(
                    x_t=identity_xt,
                    timesteps=identity_timesteps,
                    image_embedding=shuffled_images,
                    cond_drop_mask=no_drop_mask,
                )

                shuffled_x0 = self._predict_x0(
                    diffusion=diffusion,
                    x_t=identity_xt,
                    predicted_noise=shuffled_prediction,
                    timesteps=identity_timesteps,
                )

                correct_similarity = F.cosine_similarity(
                    correct_x0,
                    identity_target,
                    dim=-1,
                    eps=1e-8,
                )

                shuffled_similarity = F.cosine_similarity(
                    shuffled_x0,
                    identity_target,
                    dim=-1,
                    eps=1e-8,
                )

                valid_mask = torch.tensor(
                    [
                        (
                            character_ids[i] != shifted_ids[i]
                            and (
                                actor_ids is None
                                or actor_ids[i]
                                != actor_ids[(i - 1) % batch_size]
                            )
                        )
                        for i in range(batch_size)
                    ],
                    device=x0.device,
                    dtype=torch.bool,
                )

                valid_pairs = int(
                    valid_mask.sum().item()
                )

                if valid_pairs > 0:
                    similarity_gap = (
                        correct_similarity[valid_mask]
                        - shuffled_similarity[valid_mask]
                    )

                    ranking_gap = similarity_gap.mean()

                    ranking_loss = F.relu(
                        self.ranking_margin
                        - similarity_gap
                    ).mean()

            # -----------------------------------------------------
            # 7. Optional character prototype alignment
            # -----------------------------------------------------
            if self.lambda_prototype > 0:
                prototype_loss = (
                    1.0
                    - F.cosine_similarity(
                        correct_x0,
                        prototype_x0,
                        dim=-1,
                        eps=1e-8,
                    )
                ).mean()

        # ---------------------------------------------------------
        # 8. Combined objective
        # ---------------------------------------------------------
        total_loss = (
            noise_loss
            + self.lambda_cos * cosine_loss
            + self.lambda_recon * reconstruction_loss
            + self.lambda_contrastive * contrastive_loss
            + self.lambda_rank * ranking_loss
            + self.lambda_prototype * prototype_loss
        )

        return {
            "total": total_loss,
            "noise": noise_loss,
            "reconstruction": reconstruction_loss,
            "cosine": cosine_loss,
            "contrastive": contrastive_loss,
            "ranking": ranking_loss,
            "ranking_gap": ranking_gap.detach(),
            "prototype": prototype_loss,
            "valid_pairs": torch.tensor(
                valid_pairs,
                device=x0.device,
            ),
        }
