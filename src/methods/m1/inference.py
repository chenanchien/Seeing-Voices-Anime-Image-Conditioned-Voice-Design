
from pathlib import Path

import numpy as np
import torch

from src.methods.m1.model import M1Mapper


def load_m1(
    checkpoint_path: str | Path,
    device: str = "cpu",
) -> M1Mapper:
    """Load a trained M1 mapper from a trusted checkpoint."""
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")

    for key in (
        "model_state_dict",
        "model_state",
        "state_dict",
        "model",
    ):
        if key in checkpoint:
            state_dict = checkpoint[key]
            break
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError("Model state must be a dictionary.")

    model = M1Mapper(
        input_dim=768,
        hidden_dim=1024,
        output_dim=2048,
        normalize_output=False,
    ).to(device)

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


@torch.inference_mode()
def predict_speaker_embedding(
    model: M1Mapper,
    image_embedding: np.ndarray | torch.Tensor,
) -> np.ndarray:
    """Predict one 2048D speaker embedding from one 768D CLIP embedding."""
    image = torch.as_tensor(
        np.asarray(image_embedding),
        dtype=torch.float32,
        device=next(model.parameters()).device,
    ).reshape(1, -1)

    if image.shape != (1, 768):
        raise ValueError(
            f"Expected CLIP embedding (768,), got {tuple(image.shape)}"
        )

    if not torch.isfinite(image).all():
        raise ValueError("CLIP embedding contains non-finite values.")

    predicted = model(image).squeeze(0)

    if predicted.shape != (2048,):
        raise ValueError("Invalid M1 output dimension.")

    return predicted.float().cpu().numpy()
