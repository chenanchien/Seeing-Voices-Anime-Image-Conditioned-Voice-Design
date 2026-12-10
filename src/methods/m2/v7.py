"""Per-clip v-prediction diffusion with image-only auxiliary identity supervision."""
import math
import torch
from torch.nn import functional as F

from src.methods.m2.v6 import M2DenoiserV6, PrototypeDiffusionV6, negative_mask, norm_loss


class M2DenoiserV7(M2DenoiserV6):
    """Same conditioning backbone; output is velocity v, NOT V6 clean x0."""


class ClipDiffusionV7(PrototypeDiffusionV6):
    def __init__(self, speaker_dim=2048, num_timesteps=1000, sample_steps=50, eta=1.0):
        super().__init__(speaker_dim, num_timesteps, sample_steps)
        if not math.isfinite(eta) or not 0 <= eta <= 1:
            raise ValueError("eta must be in [0, 1]")
        self.eta = eta

    def velocity_target(self, clean, noise, t):
        a = self.alphas_cumprod[t, None]
        return a.sqrt() * noise - (1 - a).sqrt() * clean

    def clean_from_velocity(self, noisy, velocity, t):
        a = self.alphas_cumprod[t, None]
        return a.sqrt() * noisy - (1 - a).sqrt() * velocity

    @torch.no_grad()
    def set_train_statistics(self, mean, scale):
        mean = torch.as_tensor(mean, device=self.speaker_mean.device, dtype=torch.float32)
        scale = torch.as_tensor(scale, device=mean.device, dtype=torch.float32)
        if mean.shape != self.speaker_mean.shape or scale.numel() != 1 or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or scale <= 1e-8:
            raise ValueError("Invalid train-only per-clip statistics")
        self.speaker_mean.copy_(mean)
        self.speaker_scale.copy_(scale.reshape(()))
        self.statistics_fitted.fill_(True)

    @torch.inference_mode()
    def sample(self, model, image_embedding, cfg_scale=1.0, x0_max_norm=None,
               initial_noise=None, steps=None, force_unconditional=False, step_noises=None, eta=None):
        if not bool(self.statistics_fitted):
            raise ValueError("Missing training statistics")
        if x0_max_norm is not None:
            raise ValueError("V7 does not clip/calibrate generated norms")
        steps = self.sample_steps if steps is None else steps
        eta = self.eta if eta is None else eta
        if not isinstance(steps, int) or not 2 <= steps <= self.num_timesteps or not math.isfinite(eta) or not 0 <= eta <= 1 or not math.isfinite(cfg_scale) or cfg_scale < 0:
            raise ValueError("Invalid sampler parameters")
        if image_embedding.ndim != 2 or image_embedding.shape[1] != model.image_dim or not len(image_embedding) or not torch.isfinite(image_embedding).all():
            raise ValueError("Invalid image batch")
        shape = (len(image_embedding), model.speaker_dim)
        x = torch.randn(shape, device=image_embedding.device) if initial_noise is None else initial_noise.clone()
        if x.shape != shape or not torch.isfinite(x).all():
            raise ValueError("Invalid initial noise")
        if step_noises is not None and (step_noises.shape != (steps - 1, *shape) or not torch.isfinite(step_noises).all()):
            raise ValueError("Invalid paired reverse noises")
        was_training = model.training
        model.eval()
        try:
            grid = torch.linspace(self.num_timesteps - 1, 0, steps).round().long().tolist()
            for index, step in enumerate(grid):
                t = torch.full((len(x),), step, device=x.device, dtype=torch.long)
                if force_unconditional or cfg_scale == 0:
                    v = model(x, t, image_embedding, force_unconditional=True)
                else:
                    v = model(x, t, image_embedding)
                    if cfg_scale != 1:
                        null = model(x, t, image_embedding, force_unconditional=True)
                        v = null + cfg_scale * (v - null)
                a = self.alphas_cumprod[step]
                clean = a.sqrt() * x - (1 - a).sqrt() * v
                if not torch.isfinite(clean).all():
                    raise FloatingPointError("Non-finite clean prediction")
                if index == len(grid) - 1:
                    x = clean
                else:
                    previous = self.alphas_cumprod[grid[index + 1]]
                    epsilon = (1 - a).sqrt() * x + a.sqrt() * v
                    variance = eta**2 * (1 - previous) / (1 - a) * (1 - a / previous)
                    z = (step_noises[index] if step_noises is not None else torch.randn_like(x)) if eta > 0 else 0
                    x = previous.sqrt() * clean + (1 - previous - variance).clamp_min(0).sqrt() * epsilon + variance.sqrt() * z
            return self.denormalize_speaker(x)
        finally:
            model.train(was_training)


def objective_v7(model, diffusion, images, clips, prototypes, character_ids, actor_ids,
                 lambda_identity=.2, lambda_prototype=.05, lambda_contrastive=.1,
                 lambda_rank=.1, lambda_norm=.1, temperature=.1, margin=.05):
    weights = [lambda_identity, lambda_prototype, lambda_contrastive, lambda_rank, lambda_norm]
    if any(not math.isfinite(v) or v < 0 for v in weights) or not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(margin) or margin < 0:
        raise ValueError("Invalid objective settings")
    n = len(images)
    if n < 2 or len(character_ids) != n or len(actor_ids) != n or clips.shape != prototypes.shape:
        raise ValueError("Unaligned training batch")
    clean = diffusion.normalize_speaker(clips)
    t = torch.randint(diffusion.num_timesteps, (n,), device=images.device)
    noise = torch.randn_like(clean)
    noisy = diffusion.q_sample(clean, t, noise)
    predicted_v = model(noisy, t, images)
    # Primary task is ALWAYS a genuine individual utterance, never its mean.
    per_clip = F.mse_loss(predicted_v, diffusion.velocity_target(clean, noise, t))
    reconstructed = diffusion.clean_from_velocity(noisy, predicted_v, t)
    raw_norm = norm_loss(diffusion.denormalize_speaker(reconstructed), clips)
    residual_norm = norm_loss(reconstructed, clean)

    zero = predicted_v.sum() * 0
    identity = prototype_loss = contrastive = ranking = gap_value = zero
    if any(v > 0 for v in (lambda_identity, lambda_prototype, lambda_contrastive, lambda_rank)):
        # No clip/prototype data is used to construct the inputs of this branch.
        pure_noise = torch.randn_like(clean)
        terminal = torch.full_like(t, diffusion.num_timesteps - 1)
        no_drop = torch.zeros(n, dtype=torch.bool, device=images.device)
        predicted = -model(pure_noise, terminal, images, cond_drop_mask=no_drop)  # alpha_T=0 => x0=-v
        target = diffusion.normalize_speaker(prototypes)
        identity = (1 - F.cosine_similarity(predicted, target, dim=-1)).mean()
        prototype_loss = F.mse_loss(predicted, target)
        negatives = negative_mask(character_ids, actor_ids, images.device)
        valid = negatives.any(1)
        if valid.any():
            allowed = negatives | torch.eye(n, dtype=torch.bool, device=images.device)
            logits = F.normalize(predicted, dim=-1) @ F.normalize(target, dim=-1).T / temperature
            contrastive = F.cross_entropy(logits.masked_fill(~allowed, -1e9)[valid], torch.arange(n, device=images.device)[valid])
            wrong_indices = torch.arange(n, device=images.device)
            for i in torch.where(valid)[0]:
                choices = torch.where(negatives[i])[0]
                wrong_indices[i] = choices[torch.randint(len(choices), (), device=images.device)]
            wrong = -model(pure_noise, terminal, images[wrong_indices], cond_drop_mask=no_drop)
            gap = F.cosine_similarity(predicted, target, dim=-1) - F.cosine_similarity(wrong, target, dim=-1)
            gap_value = gap[valid].mean()
            ranking = F.relu(margin - gap[valid]).mean()
    total = per_clip + lambda_identity * identity + lambda_prototype * prototype_loss
    total = total + lambda_contrastive * contrastive + lambda_rank * ranking + lambda_norm * (raw_norm + residual_norm)
    return {"total": total, "per_clip_v": per_clip, "terminal_identity": identity, "prototype_aux": prototype_loss,
            "contrastive": contrastive, "ranking": ranking, "raw_norm_loss": raw_norm,
            "residual_norm_loss": residual_norm, "terminal_gap": gap_value.detach()}


def load_v7(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "M2DenoiserV7" or checkpoint.get("prediction_type") != "v":
        raise ValueError("V7 requires a per-clip velocity checkpoint; V6 cannot be resumed")
    config = checkpoint["config"]
    model = M2DenoiserV7(**config["model"]).to(device)
    diffusion = ClipDiffusionV7(speaker_dim=model.speaker_dim, **config["diffusion"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    diffusion.load_state_dict(checkpoint["diffusion_state_dict"], strict=True)
    model.eval()
    return model, diffusion, checkpoint
