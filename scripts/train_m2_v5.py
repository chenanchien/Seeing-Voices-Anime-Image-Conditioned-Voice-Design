
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from src.methods.data.diffusion_dataset_v5 import (
    DiffusionDatasetV5,
)
from src.methods.m2.diffusion import GaussianDiffusion
from src.methods.m2.model import M2Denoiser
from src.methods.m2.objectives_v5 import (
    M2ConditionalObjectiveV5,
)
from src.methods.m2.trainer import (
    create_train_loader,
    create_val_loader,
    get_device,
    set_seed,
)
from src.methods.m2.trainer_v5 import M2V5Trainer


def parse_args():
    """Parse M2 V5 training arguments."""
    parser = argparse.ArgumentParser(
        description="Train M2 V5 identity-aligned conditional DDPM."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/methods/config/m2_v5.yaml"),
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one forward/backward test without training.",
    )

    return parser.parse_args()


def load_config(config_path: Path) -> dict:
    """Load and validate the training configuration."""
    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            "The configuration must be a YAML mapping."
        )

    required_sections = (
        "name",
        "data",
        "model",
        "diffusion",
        "objective",
        "training",
        "output",
    )

    for section in required_sections:
        if section not in config:
            raise KeyError(
                f"Missing configuration section: {section}"
            )

    if not config["training"].get(
        "mean_center_speaker",
        False,
    ):
        raise ValueError(
            "M2 V5 requires mean_center_speaker: true."
        )

    if int(config["model"]["speaker_dim"]) != 2048:
        raise ValueError(
            "M2 V5 expects 2048-dimensional Qwen embeddings."
        )

    if int(config["model"]["image_dim"]) != 768:
        raise ValueError(
            "M2 V5 expects 768-dimensional CLIP embeddings."
        )

    return config


def compute_centered_speaker_statistics(
    dataset,
    speaker_dim: int = 2048,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, float]:
    """
    Compute clip-weighted training mean and centered global RMS.

    Only the training dataset's retained records are used.
    Statistics remain compatible with the V4 normalization design.
    """
    records = dataset.records

    if not records:
        raise ValueError(
            "Cannot compute statistics from an empty dataset."
        )

    num_samples = len(records)

    embedding_sum = np.zeros(
        speaker_dim,
        dtype=np.float64,
    )

    # First pass: estimate the training speaker mean.
    for start in range(0, num_samples, chunk_size):
        batch_records = records[
            start : start + chunk_size
        ]

        vectors = np.stack(
            [
                dataset.voice_embeddings[
                    record["game"]
                ][record["embedding_index"]]
                for record in batch_records
            ],
            axis=0,
        ).astype(np.float64)

        if vectors.shape[1] != speaker_dim:
            raise ValueError(
                f"Unexpected speaker shape: {vectors.shape}"
            )

        if not np.isfinite(vectors).all():
            raise ValueError(
                "Non-finite training speaker embeddings."
            )

        embedding_sum += vectors.sum(axis=0)

    speaker_mean = embedding_sum / num_samples

    # Second pass: estimate mean-centered global RMS.
    centered_squared_sum = 0.0

    for start in range(0, num_samples, chunk_size):
        batch_records = records[
            start : start + chunk_size
        ]

        vectors = np.stack(
            [
                dataset.voice_embeddings[
                    record["game"]
                ][record["embedding_index"]]
                for record in batch_records
            ],
            axis=0,
        ).astype(np.float64)

        residuals = vectors - speaker_mean

        centered_squared_sum += float(
            np.square(residuals).sum()
        )

    speaker_scale = float(
        np.sqrt(
            centered_squared_sum
            / (num_samples * speaker_dim)
        )
    )

    if (
        not np.isfinite(speaker_scale)
        or speaker_scale <= 0.0
    ):
        raise ValueError(
            "Invalid mean-centered speaker scale."
        )

    speaker_mean_tensor = torch.from_numpy(
        speaker_mean.astype(np.float32)
    )

    print("\n=== SPEAKER NORMALIZATION ===")
    print("Training clips:", num_samples)
    print(
        "Speaker mean norm:",
        f"{speaker_mean_tensor.norm().item():.6f}",
    )
    print(
        "Centered speaker scale:",
        f"{speaker_scale:.8f}",
    )

    return speaker_mean_tensor, speaker_scale


def build_datasets(config: dict):
    """Build V5 training and validation datasets."""
    data_config = config["data"]

    common_arguments = {
        "root": data_config["root"],
        "encoder": data_config["encoder"],
        "single_voice_only": data_config[
            "single_voice_only"
        ],
    }

    train_dataset = DiffusionDatasetV5(
        **common_arguments,
        split=data_config["train_split"],
        train_image_sampling=True,
    )

    val_dataset = DiffusionDatasetV5(
        **common_arguments,
        split=data_config["val_split"],
        train_image_sampling=False,
    )

    train_character_ids = {
        record["char_uid"]
        for record in train_dataset.records
    }

    val_character_ids = {
        record["char_uid"]
        for record in val_dataset.records
    }

    overlap = (
        train_character_ids
        & val_character_ids
    )

    if overlap:
        raise ValueError(
            "Training and validation characters overlap: "
            f"{sorted(overlap)[:5]}"
        )

    print("\n=== DATA SPLIT CHECK ===")
    print(
        "Training characters:",
        len(train_character_ids),
    )
    print(
        "Validation characters:",
        len(val_character_ids),
    )
    print("Character overlap:", len(overlap))

    return train_dataset, val_dataset


def build_components(
    config: dict,
    speaker_mean: torch.Tensor,
    speaker_scale: float,
    device: torch.device,
):
    """Initialize the denoiser, diffusion, and V5 objective."""
    model_config = config["model"]

    model = M2Denoiser(
        **model_config
    ).to(device)

    diffusion = GaussianDiffusion(
        **config["diffusion"],
        speaker_scale=speaker_scale,
        speaker_dim=model_config["speaker_dim"],
    ).to(device)

    diffusion.set_speaker_statistics(
        mean_vector=speaker_mean.to(device),
        scale=speaker_scale,
    )

    objective = M2ConditionalObjectiveV5(
        **config["objective"]
    ).to(device)

    print("\n=== MODEL ===")
    print("Speaker dimension:", model.speaker_dim)
    print("Image dimension:", model.image_dim)

    num_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(
        "Trainable parameters:",
        f"{num_parameters:,}",
    )

    print("\n=== V5 OBJECTIVE ===")

    for name, value in config["objective"].items():
        print(f"{name}: {value}")

    return model, diffusion, objective


def run_smoke_test(
    model,
    diffusion,
    objective,
    train_loader,
    val_loader,
    device: torch.device,
):
    """
    Test V5 forward/backward passes without optimizer updates.

    Verifies finite losses, model gradients, and validation metrics.
    """
    print("\n=== V5 SMOKE TEST ===")

    model.train()
    diffusion.eval()
    objective.train()

    batch = next(iter(train_loader))

    images = batch["image_embedding"].to(
        device=device,
        dtype=torch.float32,
    )

    speakers = batch["speaker_embedding"].to(
        device=device,
        dtype=torch.float32,
    )

    character_ids = list(
        batch["character_id"]
    )

    actor_ids = list(
        batch["actor_id"]
    )

    prototype = None

    if objective.lambda_prototype > 0:
        prototype = batch[
            "speaker_prototype"
        ].to(
            device=device,
            dtype=torch.float32,
        )

    model.zero_grad(set_to_none=True)

    losses = objective(
        model=model,
        diffusion=diffusion,
        speaker_embedding=speakers,
        image_embedding=images,
        character_ids=character_ids,
        actor_ids=actor_ids,
        speaker_prototype=prototype,
    )

    print("\nTraining batch:")
    print("Batch size:", speakers.shape[0])
    print("Images:", tuple(images.shape))
    print("Speakers:", tuple(speakers.shape))
    print("Unique characters:", len(set(character_ids)))
    print("Prototype enabled:", prototype is not None)

    print("\nLosses:")

    for name, value in losses.items():
        if isinstance(value, torch.Tensor):
            print(
                f"{name}: {value.item():.6f}"
            )

            if not torch.isfinite(value).all():
                raise RuntimeError(
                    f"Non-finite smoke-test value: {name}"
                )

    losses["total"].backward()

    num_gradients = 0
    gradient_squared_sum = 0.0

    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue

        gradient = parameter.grad

        if not torch.isfinite(gradient).all():
            raise RuntimeError(
                f"Non-finite gradient: {name}"
            )

        num_gradients += 1

        gradient_squared_sum += (
            gradient.detach()
            .float()
            .square()
            .sum()
            .item()
        )

    if num_gradients == 0:
        raise RuntimeError(
            "No model parameters received gradients."
        )

    gradient_norm = (
        gradient_squared_sum ** 0.5
    )

    print("\nBackward:")
    print(
        "Parameters with gradients:",
        num_gradients,
    )
    print(
        "Global gradient norm:",
        f"{gradient_norm:.6f}",
    )

    if not np.isfinite(gradient_norm):
        raise RuntimeError(
            "Non-finite global gradient norm."
        )

    if gradient_norm <= 0:
        raise RuntimeError(
            "Global gradient norm is zero."
        )

    # Check validation without changing model parameters.
    model.eval()
    objective.eval()

    val_batch = next(iter(val_loader))

    with torch.no_grad():
        val_images = val_batch[
            "image_embedding"
        ].to(
            device=device,
            dtype=torch.float32,
        )

        val_speakers = val_batch[
            "speaker_embedding"
        ].to(
            device=device,
            dtype=torch.float32,
        )

        val_prototype = None

        if objective.lambda_prototype > 0:
            val_prototype = val_batch[
                "speaker_prototype"
            ].to(
                device=device,
                dtype=torch.float32,
            )

        val_losses = objective(
            model=model,
            diffusion=diffusion,
            speaker_embedding=val_speakers,
            image_embedding=val_images,
            character_ids=list(
                val_batch["character_id"]
            ),
            actor_ids=list(
                val_batch["actor_id"]
            ),
            speaker_prototype=val_prototype,
        )

    print("\nValidation batch:")
    print(
        "Validation total loss:",
        f"{val_losses['total'].item():.6f}",
    )

    print(
        "Validation ranking gap:",
        f"{val_losses['ranking_gap'].item():+.6f}",
    )

    if not torch.isfinite(
        val_losses["total"]
    ):
        raise RuntimeError(
            "Non-finite validation loss."
        )

    model.zero_grad(set_to_none=True)

    print("\nV5 SMOKE TEST PASSED")
    print("No optimizer step or checkpoint was saved.")


def main():
    args = parse_args()

    config = load_config(
        args.config
    )

    seed = int(
        config["training"]["seed"]
    )

    set_seed(seed)

    device = get_device(
        config["training"]["device"]
    )

    print("\n=== M2 V5 TRAINING SETUP ===")
    print("Experiment:", config["name"])
    print("Device:", device)
    print("Seed:", seed)
    print("Smoke test:", args.smoke_test)

    train_dataset, val_dataset = build_datasets(
        config
    )

    speaker_mean, speaker_scale = (
        compute_centered_speaker_statistics(
            dataset=train_dataset,
            speaker_dim=config["model"]["speaker_dim"],
        )
    )

    train_loader = create_train_loader(
        dataset=train_dataset,
        config=config["training"],
        seed=seed,
    )

    val_loader = create_val_loader(
        dataset=val_dataset,
        config=config["training"],
    )

    model, diffusion, objective = build_components(
        config=config,
        speaker_mean=speaker_mean,
        speaker_scale=speaker_scale,
        device=device,
    )

    if args.smoke_test:
        run_smoke_test(
            model=model,
            diffusion=diffusion,
            objective=objective,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
        )
        return

    output_dir = (
        Path(config["output"]["root"])
        / config["name"]
    )

    trainer = M2V5Trainer(
        model=model,
        diffusion=diffusion,
        objective=objective,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        output_dir=output_dir,
    )

    print("\n=== STARTING M2 V5 TRAINING ===")
    print("Output directory:", output_dir)
    print(
        "Epochs:",
        config["training"]["epochs"],
    )
    print(
        "Samples per epoch:",
        config["training"]["samples_per_epoch"],
    )

    trainer.fit()


if __name__ == "__main__":
    main()
