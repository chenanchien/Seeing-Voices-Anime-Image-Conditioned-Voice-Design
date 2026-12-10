
"""Inference utilities for M2 conditional diffusion models."""

from pathlib import Path

import torch
import torch.nn as nn

from src.methods.m2.diffusion import GaussianDiffusion
from src.methods.m2.model import M2Denoiser
from src.methods.m2.model_concat_film import M2DenoiserConcatFiLM


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve the device used for M2 inference."""
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return device


def get_model_architecture(
    checkpoint: dict,
) -> str:
    """Identify the denoiser architecture stored in a checkpoint."""
    architecture = checkpoint.get("architecture")

    if architecture is None:
        architecture = checkpoint.get(
            "config", {}
        ).get(
            "architecture",
            "M2Denoiser",
        )

    return architecture


def build_model_from_checkpoint(
    checkpoint: dict,
) -> nn.Module:
    """Construct the correct denoiser for an M2 checkpoint."""
    config = checkpoint["config"]
    model_config = config["model"]

    architecture = get_model_architecture(checkpoint)

    if architecture == "M2DenoiserV7":
        from src.methods.m2.v7 import M2DenoiserV7
        if checkpoint.get("prediction_type") != "v":
            raise ValueError("V7 requires per-clip velocity metadata.")
        return M2DenoiserV7(**model_config)

    if architecture == "M2DenoiserV6":
        from src.methods.m2.v6 import M2DenoiserV6
        if checkpoint.get("prediction_type") != "x0":
            raise ValueError("V6 requires x0 prediction metadata.")
        return M2DenoiserV6(**model_config)

    if architecture in (
        "M2Denoiser",
        "film",
        "film_only",
    ):
        model = M2Denoiser(**model_config)

    elif architecture in (
        "M2DenoiserConcatFiLM",
        "concat_film",
        "early_concat_film",
    ):
        model = M2DenoiserConcatFiLM(**model_config)

    else:
        raise ValueError(
            f"Unsupported M2 architecture: {architecture}"
        )

    return model


def build_diffusion_from_checkpoint(
    checkpoint: dict,
) -> GaussianDiffusion:
    """
    Construct the DDPM using supported initialization parameters.

    Metadata such as mean_center is stored in checkpoints but
    is not a GaussianDiffusion constructor argument.
    """
    config = checkpoint["config"]
    diffusion_config = config["diffusion"]

    if get_model_architecture(checkpoint) == "M2DenoiserV7":
        from src.methods.m2.v7 import ClipDiffusionV7
        return ClipDiffusionV7(speaker_dim=config["model"]["speaker_dim"], **diffusion_config)

    if get_model_architecture(checkpoint) == "M2DenoiserV6":
        from src.methods.m2.v6 import PrototypeDiffusionV6
        return PrototypeDiffusionV6(
            speaker_dim=config["model"]["speaker_dim"],
            **diffusion_config,
        )

    supported_keys = (
        "num_timesteps",
        "beta_start",
        "beta_end",
        "speaker_scale",
        "speaker_dim",
    )

    diffusion_kwargs = {
        key: diffusion_config[key]
        for key in supported_keys
        if key in diffusion_config
    }

    # Fall back to the model dimension when it is not specified.
    if "speaker_dim" not in diffusion_kwargs:
        diffusion_kwargs["speaker_dim"] = (
            config["model"]["speaker_dim"]
        )

    diffusion = GaussianDiffusion(
        **diffusion_kwargs
    )

    return diffusion


def load_m2(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
) -> tuple[nn.Module, GaussianDiffusion, dict]:
    """
    Load an M2 denoiser and its corresponding diffusion process.

    Supported architectures:
        - M2Denoiser: FiLM-only conditioning.
        - M2DenoiserConcatFiLM: Early concatenation + FiLM.

    The architecture is detected automatically from the checkpoint.

    Args:
        checkpoint_path:
            Path to a saved M2 checkpoint.
        device:
            Target device or "auto".

    Returns:
        A tuple containing:
            model: Loaded conditional denoiser.
            diffusion: Restored GaussianDiffusion.
            checkpoint: Original checkpoint dictionary.
    """
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"M2 checkpoint not found: {checkpoint_path}"
        )

    if isinstance(device, str):
        device = resolve_device(device)

    # Only load checkpoints created by this project or trusted sources.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = (
        "config",
        "model_state_dict",
        "diffusion_state_dict",
    )

    missing_keys = [
        key
        for key in required_keys
        if key not in checkpoint
    ]

    if missing_keys:
        raise KeyError(
            f"Checkpoint is missing keys: {missing_keys}"
        )

    # Build the correct architecture before loading weights.
    model = build_model_from_checkpoint(
        checkpoint
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model = model.to(device)
    model.eval()

    # Restore the matching DDPM configuration.
    diffusion = build_diffusion_from_checkpoint(
        checkpoint
    )

    diffusion.load_state_dict(
        checkpoint["diffusion_state_dict"],
        strict=True,
    )

    diffusion = diffusion.to(device)
    diffusion.eval()

    return model, diffusion, checkpoint


@torch.inference_mode()
def predict_speaker_embeddings(
    model: nn.Module,
    diffusion: GaussianDiffusion,
    image_embeddings: torch.Tensor,
    cfg_scale: float = 1.0,
    samples_per_character: int = 1,
    x0_max_norm: float | None = None,
) -> torch.Tensor:
    """
    Generate speaker embeddings conditioned on image embeddings.

    Supports both FiLM-only and early-concatenation FiLM models.

    Args:
        model:
            Trained M2 denoising network.
        diffusion:
            DDPM process restored from the checkpoint.
        image_embeddings:
            Image embeddings with shape (B, image_dim).
        cfg_scale:
            Classifier-free guidance scale.
        samples_per_character:
            Number of generated samples per image.
        x0_max_norm:
            Optional predicted-x0 norm clipping threshold
            in normalized diffusion space.

    Returns:
        Generated raw-scale Qwen speaker embeddings
        with shape (B, K, speaker_dim).
    """
    if image_embeddings.ndim != 2:
        raise ValueError(
            "image_embeddings must have shape (B, image_dim)."
        )

    if image_embeddings.shape[1] != model.image_dim:
        raise ValueError(
            f"Expected image dimension {model.image_dim}, "
            f"got {image_embeddings.shape[1]}."
        )

    if image_embeddings.shape[0] == 0:
        raise ValueError(
            "Image batch must not be empty."
        )

    if samples_per_character < 1:
        raise ValueError(
            "samples_per_character must be >= 1."
        )

    if cfg_scale < 0:
        raise ValueError(
            "cfg_scale must be nonnegative."
        )

    if x0_max_norm is not None and x0_max_norm <= 0:
        raise ValueError(
            "x0_max_norm must be positive."
        )

    batch_size = image_embeddings.shape[0]
    model_device = next(model.parameters()).device

    image_embeddings = image_embeddings.to(
        device=model_device,
        dtype=torch.float32,
    )

    repeated_images = image_embeddings.repeat_interleave(
        samples_per_character,
        dim=0,
    )

    was_training = model.training
    model.eval()

    try:
        generated = diffusion.sample(
            model=model,
            image_embedding=repeated_images,
            cfg_scale=cfg_scale,
            x0_max_norm=x0_max_norm,
        )
    finally:
        model.train(was_training)

    return generated.reshape(
        batch_size,
        samples_per_character,
        model.speaker_dim,
    )
