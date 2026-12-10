"""V6: prototype x0 diffusion with terminal-noise identity supervision.

This is a new parameterization, not a compatible continuation of epsilon V2-V5.
The sampler never receives target embeddings or applies output norm calibration.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.methods.m2.model_concat_film import M2DenoiserConcatFiLM


class M2DenoiserV6(M2DenoiserConcatFiLM):
    """Predict standardized, mean-centered clean prototypes (x0), not epsilon."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Keep paired conditioning comparisons free of independent dropout noise.
        if kwargs.get("dropout", 0.1) != 0:
            raise ValueError("V6 requires dropout=0; classifier-free condition dropout remains supported")
        nn.init.normal_(self.output_head[-1].weight, std=0.01)
        # The old zero FiLM projection blocks image/time gradients on the first
        # update. Small modulation weights make both paths learn immediately.
        for block in self.blocks:
            nn.init.normal_(block.modulation[-1].weight, std=0.01)


class PrototypeDiffusionV6(nn.Module):
    def __init__(self, speaker_dim=2048, num_timesteps=1000, sample_steps=50):
        super().__init__()
        if speaker_dim < 1 or num_timesteps < 2 or not 2 <= sample_steps <= num_timesteps:
            raise ValueError("Invalid diffusion dimensions/timestep count")
        self.num_timesteps, self.sample_steps = num_timesteps, sample_steps
        t = torch.linspace(0, 1, num_timesteps + 1, dtype=torch.float64)
        alpha = torch.cos((t + .008) / 1.008 * math.pi / 2).square()
        alpha = (alpha / alpha[0])[1:].float()
        alpha[-1] = 0.0  # Training terminal input exactly matches pure-noise inference.
        self.register_buffer("alphas_cumprod", alpha)
        self.register_buffer("speaker_mean", torch.zeros(speaker_dim))
        self.register_buffer("speaker_scale", torch.ones(()))
        self.register_buffer("statistics_fitted", torch.tensor(False))

    @torch.no_grad()
    def fit_statistics(self, train_prototypes):
        if train_prototypes.ndim != 2 or train_prototypes.shape[1] != len(self.speaker_mean) or len(train_prototypes) < 2:
            raise ValueError("Expected >=2 training prototypes")
        if not torch.isfinite(train_prototypes).all():
            raise ValueError("Non-finite training prototypes")
        mean = train_prototypes.mean(0)
        scale = (train_prototypes - mean).square().mean().sqrt()
        if scale <= 1e-8:
            raise ValueError("Training prototypes have no variance")
        self.speaker_mean.copy_(mean)
        self.speaker_scale.copy_(scale)
        self.statistics_fitted.fill_(True)

    def normalize_speaker(self, raw):
        return (raw - self.speaker_mean) / self.speaker_scale

    def denormalize_speaker(self, x0):
        return self.speaker_mean + self.speaker_scale * x0

    def q_sample(self, x0, t, noise=None):
        noise = torch.randn_like(x0) if noise is None else noise
        a = self.alphas_cumprod[t, None]
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    @torch.inference_mode()
    def sample(self, model, image_embedding, cfg_scale=1.0, x0_max_norm=None,
               initial_noise=None, steps=None, force_unconditional=False):
        if not bool(self.statistics_fitted):
            raise ValueError("Training statistics have not been fitted/restored")
        if x0_max_norm is not None:
            raise ValueError("V6 reports uncalibrated norms; x0_max_norm is unsupported")
        steps = self.sample_steps if steps is None else steps
        if not isinstance(steps, int) or not 2 <= steps <= self.num_timesteps or not math.isfinite(cfg_scale) or cfg_scale < 0:
            raise ValueError("Invalid sampling steps or CFG scale")
        if image_embedding.ndim != 2 or image_embedding.shape[1] != model.image_dim or not len(image_embedding):
            raise ValueError("Invalid image batch")
        shape = (len(image_embedding), model.speaker_dim)
        x = torch.randn(shape, device=image_embedding.device) if initial_noise is None else initial_noise.clone()
        if x.shape != shape or not torch.isfinite(x).all() or not torch.isfinite(image_embedding).all():
            raise ValueError("Invalid initial noise/image values")
        was_training = model.training
        model.eval()
        try:
            grid = torch.linspace(self.num_timesteps - 1, 0, steps).round().long().tolist()
            for index, step in enumerate(grid):
                t = torch.full((len(x),), step, device=x.device, dtype=torch.long)
                if force_unconditional or cfg_scale == 0:
                    clean = model(x, t, image_embedding, force_unconditional=True)
                else:
                    clean = model(x, t, image_embedding)
                    if cfg_scale != 1:
                        null = model(x, t, image_embedding, force_unconditional=True)
                        clean = null + cfg_scale * (clean - null)
                if not torch.isfinite(clean).all():
                    raise FloatingPointError("Non-finite V6 denoising output")
                if index == len(grid) - 1:
                    x = clean
                else:
                    a, previous = self.alphas_cumprod[step], self.alphas_cumprod[grid[index + 1]]
                    epsilon = (x - a.sqrt() * clean) / (1 - a).sqrt()
                    x = previous.sqrt() * clean + (1 - previous).sqrt() * epsilon
            return self.denormalize_speaker(x)
        finally:
            model.train(was_training)


def negative_mask(character_ids, actor_ids, device):
    actors = [set(filter(None, value.split("|"))) for value in actor_ids]
    return torch.tensor([[i != j and character_ids[i] != character_ids[j] and not (actors[i] & actors[j])
                          for j in range(len(character_ids))] for i in range(len(character_ids))], device=device)


def norm_loss(predicted, target):
    return (predicted.norm(dim=-1).clamp_min(1e-6).log()
            - target.norm(dim=-1).clamp_min(1e-6).log()).square().mean()


def objective_v6(model, diffusion, images, targets, character_ids, actor_ids,
                 lambda_terminal=1.0, lambda_cosine=0.5, lambda_norm=1.0,
                 lambda_contrastive=0.1, lambda_rank=0.2, temperature=0.1, margin=0.05):
    weights = [lambda_terminal, lambda_cosine, lambda_norm, lambda_contrastive, lambda_rank]
    if any(not math.isfinite(v) or v < 0 for v in weights) or temperature <= 0 or margin < 0:
        raise ValueError("Invalid objective hyperparameters")
    n = len(images)
    if n < 2 or len(character_ids) != n or len(actor_ids) != n:
        raise ValueError("Training requires >=2 samples with aligned identities")
    x0 = diffusion.normalize_speaker(targets)
    t = torch.randint(diffusion.num_timesteps, (n,), device=images.device)
    noisy = diffusion.q_sample(x0, t)
    predicted = model(noisy, t, images)  # Shared image/null dropout on both condition paths.
    denoise = F.mse_loss(predicted, x0)

    # This pass contains NO target signal in its input. It matches inference x_T.
    pure_noise = torch.randn_like(x0)
    terminal_t = torch.full_like(t, diffusion.num_timesteps - 1)
    no_drop = torch.zeros(n, dtype=torch.bool, device=images.device)
    terminal = model(pure_noise, terminal_t, images, cond_drop_mask=no_drop)
    terminal_mse = F.mse_loss(terminal, x0)
    cosine = (1 - F.cosine_similarity(terminal, x0, dim=-1)).mean()
    raw_pred = diffusion.denormalize_speaker(predicted)
    raw_terminal = diffusion.denormalize_speaker(terminal)
    raw_norm = (norm_loss(raw_pred, targets) + norm_loss(raw_terminal, targets)) / 2
    residual_norm = (norm_loss(predicted, x0) + norm_loss(terminal, x0)) / 2
    negatives = negative_mask(character_ids, actor_ids, images.device)
    valid = negatives.any(1)
    logits = F.normalize(terminal, dim=-1) @ F.normalize(x0, dim=-1).T / temperature
    allowed = negatives | torch.eye(n, dtype=torch.bool, device=images.device)
    contrastive = (F.cross_entropy(logits.masked_fill(~allowed, -1e9)[valid],
                                  torch.arange(n, device=images.device)[valid]) if valid.any() else terminal.sum() * 0)
    # Sample wrong images only from distinct characters and non-overlapping actors.
    wrong_indices = torch.arange(n, device=images.device)
    for i in range(n):
        choices = torch.where(negatives[i])[0]
        if len(choices):
            wrong_indices[i] = choices[torch.randint(len(choices), (), device=images.device)]
    wrong = model(pure_noise, terminal_t, images[wrong_indices], cond_drop_mask=no_drop)
    gap = F.cosine_similarity(terminal, x0, dim=-1) - F.cosine_similarity(wrong, x0, dim=-1)
    ranking = F.relu(margin - gap[valid]).mean() if valid.any() else terminal.sum() * 0
    total = denoise + lambda_terminal * terminal_mse + lambda_cosine * cosine + lambda_norm * (raw_norm + residual_norm)
    total = total + lambda_contrastive * contrastive + lambda_rank * ranking
    return {"total": total, "denoise_x0": denoise, "terminal_x0": terminal_mse,
            "terminal_cosine_loss": cosine, "raw_norm_loss": raw_norm, "residual_norm_loss": residual_norm,
            "contrastive": contrastive, "ranking": ranking,
            "terminal_gap": gap[valid].mean().detach() if valid.any() else total.detach() * 0}


def load_v6(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") != "M2DenoiserV6" or checkpoint.get("prediction_type") != "x0":
        raise ValueError("Not a V6 x0 checkpoint; epsilon checkpoints cannot be reused")
    config = checkpoint["config"]
    model = M2DenoiserV6(**config["model"]).to(device)
    diffusion = PrototypeDiffusionV6(speaker_dim=model.speaker_dim, **config["diffusion"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    diffusion.load_state_dict(checkpoint["diffusion_state_dict"], strict=True)
    model.eval()
    return model, diffusion, checkpoint
