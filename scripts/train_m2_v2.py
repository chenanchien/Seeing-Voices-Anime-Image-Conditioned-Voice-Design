
import argparse
from pathlib import Path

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
    """Parse M2 V2 training arguments."""
    parser = argparse.ArgumentParser(
        description="Train M2 V2 conditional diffusion."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/methods/config/m2_v2.yaml"),
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=None,
    )
    parser.add_argument("--batch-size", type=int, default=None)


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

    print(f"Experiment: {config['name']}", flush=True)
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

    train_ids = {
        record["char_uid"] for record in train_dataset.records
    }
    val_ids = {
        record["char_uid"] for record in val_dataset.records
    }

    if train_ids & val_ids:
        raise RuntimeError("Train/Val character overlap.")

    speaker_scale = compute_speaker_scale(train_dataset)

    print(f"Train utterances: {len(train_dataset):,}")
    print(f"Train characters: {len(train_ids):,}")
    print(f"Val utterances: {len(val_dataset):,}")
    print(f"Val characters: {len(val_ids):,}")
    print(f"Speaker RMS scale: {speaker_scale:.6f}")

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

    objective = M2ConditionalObjective(
        **config["objective"]
    )

    output_dir = (
        Path(config["output"]["root"]) / config["name"]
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
            raise ValueError("--checkpoint is required with --diagnose.")

        checkpoint = torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=False,
        )

        print("Checkpoint keys:", list(checkpoint.keys()))

        model_state = checkpoint.get(
            "model_state_dict",
            checkpoint.get("model"),
        )

        if model_state is None:
            raise KeyError("Model weights not found in checkpoint.")

        trainer.model.load_state_dict(model_state, strict=True)

        print(f"Loaded checkpoint: {args.checkpoint}")
        trainer.diagnose_timesteps(repeats=5)
    else:
        trainer.fit()


if __name__ == "__main__":
    main()
