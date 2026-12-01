
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def parse_args():
    """Parse M2 V4 evaluation arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate M2 V4 speaker embeddings."
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--oracle",
        type=Path,
        default=Path(
            "data/embeddings/qwen-speaker/speaker_prototypes.npz"
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "outputs/m2/m2-v4-mean-centered/best.pt"
        ),
    )

    return parser.parse_args()


def normalize(x):
    """L2-normalize vectors along the final dimension."""
    return F.normalize(x, p=2, dim=-1)


def mean_off_diagonal_cosine(embeddings):
    """Compute average pairwise cosine between different characters."""
    if len(embeddings) < 2:
        return float("nan")

    normalized = normalize(embeddings)
    similarity = normalized @ normalized.T

    mask = ~torch.eye(
        len(embeddings),
        dtype=torch.bool,
    )

    return similarity[mask].mean().item()


def main():
    args = parse_args()

    with np.load(args.predictions, allow_pickle=False) as data:
        pred_keys = [str(key) for key in data["keys"]]
        pred_emb = np.asarray(data["emb"], dtype=np.float32)

    with np.load(args.oracle, allow_pickle=False) as data:
        oracle_keys = [str(key) for key in data["keys"]]
        oracle_emb = np.asarray(data["emb"], dtype=np.float32)

    if pred_emb.ndim != 2 or pred_emb.shape[1] != 2048:
        raise ValueError("Predictions must have shape (N, 2048).")

    if oracle_emb.ndim != 2 or oracle_emb.shape[1] != 2048:
        raise ValueError("Oracle must have shape (N, 2048).")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    diffusion_state = checkpoint["diffusion_state_dict"]

    speaker_mean = diffusion_state["speaker_mean"].float()

    oracle_lookup = {
        key: index
        for index, key in enumerate(oracle_keys)
    }

    matched_predictions = []
    matched_oracles = []
    matched_keys = []

    for index, key in enumerate(pred_keys):
        if key not in oracle_lookup:
            continue

        matched_predictions.append(pred_emb[index])
        matched_oracles.append(oracle_emb[oracle_lookup[key]])
        matched_keys.append(key)

    if not matched_keys:
        raise RuntimeError("No matching character IDs found.")

    predictions = torch.from_numpy(
        np.stack(matched_predictions)
    )

    oracles = torch.from_numpy(
        np.stack(matched_oracles)
    )

    if speaker_mean.shape != (2048,):
        raise ValueError("Unexpected speaker mean shape.")

    pred_centered = predictions - speaker_mean
    oracle_centered = oracles - speaker_mean

    raw_cosine = F.cosine_similarity(
        predictions,
        oracles,
        dim=-1,
    )

    centered_cosine = F.cosine_similarity(
        pred_centered,
        oracle_centered,
        dim=-1,
    )

    print("\n=== M2 V4 EVALUATION ===")
    print("Matched characters:", len(matched_keys))
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Mean vector norm:", speaker_mean.norm().item())

    print("\n=== PER-CHARACTER RESULTS ===")

    for index, key in enumerate(matched_keys):
        print(
            f"{key} | "
            f"Pred Norm: {predictions[index].norm().item():.4f} | "
            f"Oracle Norm: {oracles[index].norm().item():.4f} | "
            f"Raw Cosine: {raw_cosine[index].item():.4f} | "
            f"Centered Cosine: {centered_cosine[index].item():.4f}"
        )

    print("\n=== SUMMARY ===")
    print("Mean raw cosine:", raw_cosine.mean().item())
    print(
        "Mean centered cosine:",
        centered_cosine.mean().item(),
    )

    print(
        "Predicted inter-character cosine:",
        mean_off_diagonal_cosine(predictions),
    )

    print(
        "Oracle inter-character cosine:",
        mean_off_diagonal_cosine(oracles),
    )

    print(
        "Predicted centered inter-character cosine:",
        mean_off_diagonal_cosine(pred_centered),
    )

    print(
        "Oracle centered inter-character cosine:",
        mean_off_diagonal_cosine(oracle_centered),
    )


if __name__ == "__main__":
    main()
