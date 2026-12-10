
import argparse
from pathlib import Path

import yaml

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.diffusion import GaussianDiffusion
from src.methods.m2.model import M2Denoiser
from src.methods.m2.trainer import (
    M2Trainer,
    compute_speaker_scale,
    create_train_loader,
    create_val_loader,
    get_device,
    set_seed,
)


def parse_args():
    """Parse M2 training arguments."""
    parser = argparse.ArgumentParser(
        description="Train the M2 conditional speaker diffusion model."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/methods/config/m2.yaml"),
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

    return parser.parse_args()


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

    print(f"Experiment: {config['name']}")
    print(f"Device: {device}", flush=True)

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

    train_characters = {
        record["char_uid"] for record in train_dataset.records
    }
    val_characters = {
        record["char_uid"] for record in val_dataset.records
    }

    if train_characters & val_characters:
        raise RuntimeError(
            "Train and validation character sets overlap."
        )

    speaker_scale = compute_speaker_scale(train_dataset)

    print(f"Train utterances: {len(train_dataset):,}")
    print(f"Train characters: {len(train_characters):,}")
    print(f"Val utterances: {len(val_dataset):,}")
    print(f"Val characters: {len(val_characters):,}")
    print(f"Speaker RMS scale: {speaker_scale:.6f}", flush=True)

    train_loader = create_train_loader(
        dataset=train_dataset,
        config=config["training"],
        seed=int(config["training"]["seed"]),
    )

    val_loader = create_val_loader(
        dataset=val_dataset,
        config=config["training"],
    )

    model = M2Denoiser(**config["model"])

    diffusion = GaussianDiffusion(
        **config["diffusion"],
        speaker_scale=speaker_scale,
    )

    output_dir = Path(config["output"]["root"]) / config["name"]

    trainer = M2Trainer(
        model=model,
        diffusion=diffusion,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device,
        output_dir=output_dir,
    )

    print(
        "Trainable parameters:",
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}",
        flush=True,
    )

    trainer.fit()


if __name__ == "__main__":
    main()
