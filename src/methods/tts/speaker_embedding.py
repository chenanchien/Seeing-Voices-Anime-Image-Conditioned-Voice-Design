
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def prepare_speaker_embedding(
    embedding: np.ndarray | torch.Tensor,
    prototype_path: str | Path | None = None,
) -> torch.Tensor:
    """Validate and optionally calibrate a Qwen speaker embedding."""
    vector = torch.as_tensor(
        np.asarray(embedding),
        dtype=torch.float32,
    ).reshape(-1)

    if vector.numel() != 2048:
        raise ValueError("Speaker embedding must have 2048 dimensions.")

    if not torch.isfinite(vector).all():
        raise ValueError("Speaker embedding contains non-finite values.")

    norm = torch.linalg.vector_norm(vector)

    if norm.item() < 1e-8:
        raise ValueError("Speaker embedding has near-zero norm.")

    if prototype_path is not None:
        with np.load(prototype_path, allow_pickle=False) as data:
            prototypes = np.asarray(data["emb"], dtype=np.float32)

        if prototypes.ndim != 2 or prototypes.shape[1] != 2048:
            raise ValueError("Expected Qwen prototypes with shape (N, 2048).")

        if not np.isfinite(prototypes).all():
            raise ValueError("Qwen prototypes contain non-finite values.")

        prototype_norms = np.linalg.norm(prototypes, axis=1)
        valid_norms = prototype_norms[prototype_norms > 1e-8]

        if len(valid_norms) == 0:
            raise ValueError("All Qwen prototypes have zero norm.")

        target_norm = float(np.median(valid_norms))

        vector = F.normalize(vector, dim=0) * target_norm

    return vector
