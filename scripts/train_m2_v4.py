
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.diffusion import GaussianDiffusion
from src.methods.m2.model import M2Denoiser
from src.methods.m2.objectives import M2ConditionalObjective
from src.methods.m2.trainer import (
    compute_speaker_scale,
    create_train_loader,
    create_val_loader,
    get_device,
    set_seed,
)
from src.methods.m2.trainer_v2 import M2V2Trainer


def parse_args():
    """Parse M2 conditional diffusion training arguments."""
    parser = argparse.ArgumentParser(
        description="Train M2 conditional diffusion."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/methods/config/m2_v4.yaml"),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Run timestep-wise validation without training.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint to load for diagnostics.",
    )

    return parser.parse_args()


def compute_centered_speaker_statistics(
    dataset: DiffusionDataset,
    speaker_dim: int = 2048,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, float]:
    """
    Compute the speaker mean and centered RMS scale.

    Statistics are computed from every valid training utterance.
    Each utterance contributes equally, matching the training
    dataset's sampling distribution.

    Returns:
        mean_vector: Tensor with shape (speaker_dim,).
        centered_scale: Global per-dimension RMS of centered data.
    """
    if dataset.split != "train":
        raise ValueError(
            "Speaker statistics must use the training split."
        )

    if len(dataset.records) == 0:
        raise ValueError("Training dataset is empty.")

    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    count = 0
    total = np.zeros(speaker_dim, dtype=np.float64)

    # First pass: compute the global mean vector.
    for game, embeddings in dataset.voice_embeddings.items():
        indices = np.asarray(
            [
                record["embedding_index"]
                for record in dataset.records
                if record["game"] == game
            ],
            dtype=np.int64,
        )

        if indices.size == 0:
            continue

        if embeddings.ndim != 2 or embeddings.shape[1] != speaker_dim:
            raise ValueError(
                f"Unexpected speaker embedding shape for {game}: "
                f"{embeddings.shape}"
            )

        for start in range(0, len(indices), chunk_size):
            batch_indices = indices[start:start + chunk_size]

            batch = np.asarray(
                embeddings[batch_indices],
                dtype=np.float64,
            )

            total += batch.sum(axis=0)
            count += len(batch)

    if count != len(dataset.records):
        raise RuntimeError(
            f"Statistics count mismatch: {count} vs "
            f"{len(dataset.records)}."
        )

    mean_vector = total / count

    # Second pass: compute centered RMS without stacking all clips.
    squared_error_sum = 0.0

    for game, embeddings in dataset.voice_embeddings.items():
        indices = np.asarray(
            [
                record["embedding_index"]
                for record in dataset.records
                if record["game"] == game
            ],
            dtype=np.int64,
        )

        for start in range(0, len(indices), chunk_size):
            batch_indices = indices[start:start + chunk_size]

            batch = np.asarray(
                embeddings[batch_indices],
                dtype=np.float64,
            )

            centered = batch - mean_vector
            squared_error_sum += np.square(centered).sum()

    centered_scale = float(
        np.sqrt(
            squared_error_sum / (count * speaker_dim)
        )
    )

    if not np.isfinite(centered_scale) or centered_scale <= 0:
        raise ValueError("Invalid centered speaker scale.")

    if not np.isfinite(mean_vector).all():
        raise ValueError("Invalid speaker mean vector.")

    mean_vector_tensor = torch.from_numpy(
        mean_vector.astype(np.float32)
    )

    return mean_vector_tensor, centered_scale


def main():
    args = parse_args()

    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    if args.samples_per_epoch is not None:
        config["training"]["samples_per_epoch"] = (
            args.samples_per_epoch
        )

    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size

    set_seed(int(config["training"]["seed"]))

    device = get_device(config["training"]["device"])
    root = Path(config["data"]["root"])

    # V3-C enables training-set mean centering.
    # Older configurations remain uncentered by default.
    if config["training"].get("mean_center_speaker") is not True:
        raise ValueError(
            "M2 V4 requires training.mean_center_speaker: true."
        )

    mean_center_speaker = True

    print(f"Experiment: {config['name']}", flush=True)
    print(f"Device: {device}", flush=True)
    print(
        f"Speaker mean centering: {mean_center_speaker}",
        flush=True,
    )

    train_dataset = DiffusionDataset(
        root=root,
        split=config["data"]["train_split"],
        encoder=config["data"]["encoder"],
        single_voice_only=config["data"]["single_voice_only"],
        train_image_sampling=True,
    )

    val_dataset = DiffusionDataset(
        root=root,
        split=config["data"]["val_split"],
        encoder=config["data"]["encoder"],
        single_voice_only=config["data"]["single_voice_only"],
        train_image_sampling=False,
    )

    train_ids = {
        record["char_uid"]
        for record in train_dataset.records
    }

    val_ids = {
        record["char_uid"]
        for record in val_dataset.records
    }

    if train_ids & val_ids:
        raise RuntimeError("Train/Val character overlap.")

    if mean_center_speaker and train_dataset.split != "train":
        raise ValueError(
            "Mean centering requires train_split: train."
        )

    speaker_dim = int(
        config["model"].get("speaker_dim", 2048)
    )

    if mean_center_speaker:
        speaker_mean, speaker_scale = (
            compute_centered_speaker_statistics(
                dataset=train_dataset,
                speaker_dim=speaker_dim,
            )
        )

        print("\n=== M2 V4 SPEAKER STATISTICS ===")
        print(f"Training utterances: {len(train_dataset):,}")
        print(
            "Mean vector norm:",
            f"{speaker_mean.norm().item():.6f}",
        )
        print(
            "Centered speaker RMS scale:",
            f"{speaker_scale:.9f}",
        )
        print(
            "Normalized mean vector:",
            f"{(speaker_mean / speaker_scale).norm().item():.4f}",
        )
    else:
        speaker_mean = torch.zeros(
            speaker_dim,
            dtype=torch.float32,
        )

        speaker_scale = compute_speaker_scale(
            train_dataset
        )

    print(f"\nTrain utterances: {len(train_dataset):,}")
    print(f"Train characters: {len(train_ids):,}")
    print(f"Val utterances: {len(val_dataset):,}")
    print(f"Val characters: {len(val_ids):,}")
    print(f"Speaker RMS scale: {speaker_scale:.9f}")

    train_loader = create_train_loader(
        dataset=train_dataset,
        config=config["training"],
        seed=int(config["training"]["seed"]),
    )

    val_loader = create_val_loader(
        dataset=val_dataset,
        config=config["training"],
    )

    model = M2Denoiser(
        **config["model"]
    )

    diffusion = GaussianDiffusion(
        **config["diffusion"],
        speaker_scale=speaker_scale,
        speaker_dim=speaker_dim,
    )

    diffusion.set_speaker_statistics(
        mean_vector=speaker_mean,
        scale=speaker_scale,
    )

    objective = M2ConditionalObjective(
        **config["objective"]
    )

    output_dir = (
        Path(config["output"]["root"])
        / config["name"]
    )

    print(
        "Trainable parameters:",
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )

    trainer = M2V2Trainer(
        model=model,
        diffusion=diffusion,
        objective=objective,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        output_dir=output_dir,
    )

    if args.diagnose:
        if args.checkpoint is None:
            raise ValueError(
                "--checkpoint is required with --diagnose."
            )

        checkpoint = torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=False,
        )

        print(
            "Checkpoint keys:",
            list(checkpoint.keys()),
        )

        model_state = checkpoint.get(
            "model_state_dict",
            checkpoint.get("model"),
        )

        if model_state is None:
            raise KeyError(
                "Model weights not found in checkpoint."
            )

        trainer.model.load_state_dict(
            model_state,
            strict=True,
        )

        diffusion_state = checkpoint.get(
            "diffusion_state_dict"
        )

        if diffusion_state is None:
            raise KeyError(
                "Diffusion state not found in checkpoint."
            )

        trainer.diffusion.load_state_dict(
            diffusion_state,
            strict=True,
        )

        print(
            f"Loaded checkpoint: {args.checkpoint}",
            flush=True,
        )

        print(
            "Checkpoint speaker scale:",
            f"{trainer.diffusion.speaker_scale.item():.9f}",
        )

        print(
            "Checkpoint speaker mean norm:",
            f"{trainer.diffusion.speaker_mean.norm().item():.6f}",
        )

        trainer.diagnose_timesteps(
            repeats=5
        )
    else:
        trainer.fit()


if __name__ == "__main__":
    main()
