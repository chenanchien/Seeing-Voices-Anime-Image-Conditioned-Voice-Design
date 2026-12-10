
"""Train M2 with early image concatenation and FiLM conditioning."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import (
    DataLoader,
    Subset,
    WeightedRandomSampler,
)

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.diffusion import GaussianDiffusion
from src.methods.m2.model_concat_film import M2DenoiserConcatFiLM


def parse_args():
    """Parse training arguments."""
    parser = argparse.ArgumentParser(
        description="Train M2 early-concatenation FiLM DDPM."
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/m2/m2-concat-film"),
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="clip-l14",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--samples-per-epoch",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-2,
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--single-voice-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--amp",
        action="store_true",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
    )

    # Model configuration.
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--num-blocks",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--time-embedding-dim",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
    )
    parser.add_argument(
        "--condition-dropout",
        type=float,
        default=0.1,
    )

    # Diffusion configuration.
    parser.add_argument(
        "--num-timesteps",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--beta-start",
        type=float,
        default=1e-4,
    )
    parser.add_argument(
        "--beta-end",
        type=float,
        default=0.02,
    )

    return parser.parse_args()


def set_seed(seed):
    """Set reproducible random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    """Resolve the requested training device."""
    if name == "cpu":
        return torch.device("cpu")

    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )
        return torch.device("cuda")

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def build_dataset(args, split, train_image_sampling):
    """Load the existing image-speaker diffusion dataset."""
    return DiffusionDataset(
        root=args.root,
        split=split,
        encoder=args.encoder,
        single_voice_only=args.single_voice_only,
        train_image_sampling=train_image_sampling,
    )


def build_train_loader(dataset, args):
    """
    Build a character-balanced train loader.

    A character with fewer utterances receives a larger
    sampling weight per utterance.
    """
    counts = Counter(
        record["char_uid"]
        for record in dataset.records
    )

    weights = torch.tensor(
        [
            1.0 / counts[record["char_uid"]]
            for record in dataset.records
        ],
        dtype=torch.double,
    )

    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=args.samples_per_epoch,
        replacement=True,
    )

    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def build_validation_loader(dataset, args):
    """Evaluate one deterministic clip per unique character."""
    seen = set()
    indices = []

    for index, record in enumerate(dataset.records):
        character_id = record["char_uid"]

        if character_id in seen:
            continue

        seen.add(character_id)
        indices.append(index)

    validation_subset = Subset(
        dataset,
        indices,
    )

    return DataLoader(
        validation_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


@torch.no_grad()
def compute_speaker_statistics(dataset, num_workers=0):
    """
    Compute training-set mean and global residual RMS.

    All retained training utterances contribute to the
    statistics, independently of character-balanced sampling.
    """
    print("\nComputing training speaker statistics...")

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False,
    )

    total_count = 0
    total_sum = None
    total_sum_sq = None

    for batch in loader:
        speakers = batch["speaker_embedding"].double()

        if total_sum is None:
            dimension = speakers.shape[-1]
            total_sum = torch.zeros(
                dimension,
                dtype=torch.float64,
            )
            total_sum_sq = torch.zeros(
                dimension,
                dtype=torch.float64,
            )

        total_sum += speakers.sum(dim=0)
        total_sum_sq += speakers.square().sum(dim=0)
        total_count += speakers.shape[0]

    if total_count == 0:
        raise RuntimeError(
            "Training dataset contains no speaker embeddings."
        )

    mean = total_sum / total_count

    per_dimension_variance = (
        total_sum_sq / total_count
        - mean.square()
    ).clamp_min(0.0)

    scale = per_dimension_variance.mean().sqrt().item()

    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError(
            "Invalid speaker normalization scale."
        )

    print("Training utterances:", total_count)
    print("Speaker mean norm:", f"{mean.norm().item():.6f}")
    print("Speaker residual RMS:", f"{scale:.8f}")

    return mean.float(), scale


def create_model(args, speaker_dim, image_dim):
    """Construct the new early-concatenation FiLM denoiser."""
    return M2DenoiserConcatFiLM(
        speaker_dim=speaker_dim,
        image_dim=image_dim,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
        time_embedding_dim=args.time_embedding_dim,
        dropout=args.dropout,
        condition_dropout=args.condition_dropout,
    )


def create_diffusion(args, speaker_dim, mean, scale):
    """Construct DDPM with training-set speaker normalization."""
    diffusion = GaussianDiffusion(
        num_timesteps=args.num_timesteps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        speaker_scale=scale,
        speaker_dim=speaker_dim,
    )

    diffusion.set_speaker_statistics(
        mean_vector=mean,
        scale=scale,
    )

    return diffusion


def make_noise_prediction_batch(
    diffusion,
    speakers,
):
    """Generate noisy speaker embeddings and target noise."""
    x0 = diffusion.normalize_speaker(speakers)

    batch_size = x0.shape[0]

    timesteps = torch.randint(
        low=0,
        high=diffusion.num_timesteps,
        size=(batch_size,),
        device=x0.device,
    )

    xt, target_noise = diffusion.q_sample(
        x_0=x0,
        timesteps=timesteps,
    )

    return xt, timesteps, target_noise


def train_one_epoch(
    model,
    diffusion,
    loader,
    optimizer,
    device,
    grad_clip,
    use_amp,
):
    """Train the conditional denoiser for one epoch."""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        images = batch["image_embedding"].to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        speakers = batch["speaker_embedding"].to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        xt, timesteps, target_noise = (
            make_noise_prediction_batch(
                diffusion=diffusion,
                speakers=speakers,
            )
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=use_amp,
        ):
            predicted_noise = model(
                x_t=xt,
                timesteps=timesteps,
                image_embedding=images,
            )

            loss = F.mse_loss(
                predicted_noise.float(),
                target_noise.float(),
            )

        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=grad_clip,
            )

        optimizer.step()

        batch_size = speakers.shape[0]

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


@torch.inference_mode()
def validate_one_epoch(
    model,
    diffusion,
    loader,
    device,
    seed,
):
    """
    Evaluate correct, shuffled, and unconditional conditioning.

    A fixed validation seed makes results more comparable
    across epochs. All three conditions share the same x_t.
    """
    model.eval()

    # Use a separate RNG for reproducible validation noise.
    generator = torch.Generator(
        device=device.type
    ).manual_seed(seed)

    totals = {
        "correct": 0.0,
        "shuffled": 0.0,
        "unconditional": 0.0,
    }

    total_samples = 0

    for batch in loader:
        images = batch["image_embedding"].to(
            device=device,
            dtype=torch.float32,
        )

        speakers = batch["speaker_embedding"].to(
            device=device,
            dtype=torch.float32,
        )

        x0 = diffusion.normalize_speaker(speakers)

        batch_size = speakers.shape[0]

        timesteps = torch.randint(
            low=0,
            high=diffusion.num_timesteps,
            size=(batch_size,),
            device=device,
            generator=generator,
        )

        noise = torch.randn(
            x0.shape,
            device=device,
            dtype=x0.dtype,
            generator=generator,
        )

        xt, target_noise = diffusion.q_sample(
            x_0=x0,
            timesteps=timesteps,
            noise=noise,
        )

        predicted_correct = model(
            x_t=xt,
            timesteps=timesteps,
            image_embedding=images,
        )

        predicted_unconditional = model(
            x_t=xt,
            timesteps=timesteps,
            image_embedding=images,
            force_unconditional=True,
        )

        # Batch-level shuffle is only a quick diagnostic.
        # A separate actor-aware evaluation is used later.
        if batch_size > 1:
            shuffled_images = images.roll(
                shifts=1,
                dims=0,
            )

            predicted_shuffled = model(
                x_t=xt,
                timesteps=timesteps,
                image_embedding=shuffled_images,
            )
        else:
            predicted_shuffled = predicted_correct

        errors = {
            "correct": F.mse_loss(
                predicted_correct,
                target_noise,
            ),
            "shuffled": F.mse_loss(
                predicted_shuffled,
                target_noise,
            ),
            "unconditional": F.mse_loss(
                predicted_unconditional,
                target_noise,
            ),
        }

        for key, value in errors.items():
            totals[key] += value.item() * batch_size

        total_samples += batch_size

    results = {
        key: value / max(total_samples, 1)
        for key, value in totals.items()
    }

    results["shuffle_gap"] = (
        results["shuffled"] - results["correct"]
    )

    results["unconditional_gap"] = (
        results["unconditional"] - results["correct"]
    )

    return results


def make_config(args, speaker_dim, image_dim):
    """Create checkpoint metadata for model reconstruction."""
    return {
        "name": "m2-concat-film",
        "architecture": "M2DenoiserConcatFiLM",
        "data": {
            "encoder": args.encoder,
            "single_voice_only": args.single_voice_only,
            "train_split": "train",
            "val_split": "val",
        },
        "model": {
            "speaker_dim": speaker_dim,
            "image_dim": image_dim,
            "hidden_dim": args.hidden_dim,
            "num_blocks": args.num_blocks,
            "time_embedding_dim": args.time_embedding_dim,
            "dropout": args.dropout,
            "condition_dropout": args.condition_dropout,
        },
        "diffusion": {
            "num_timesteps": args.num_timesteps,
            "beta_start": args.beta_start,
            "beta_end": args.beta_end,
            "mean_center": True,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "samples_per_epoch": args.samples_per_epoch,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "grad_clip": args.grad_clip,
        },
    }


def save_checkpoint(
    path,
    epoch,
    model,
    diffusion,
    optimizer,
    config,
    metrics,
):
    """Save a training checkpoint."""
    checkpoint = {
        "epoch": epoch,
        "architecture": "M2DenoiserConcatFiLM",
        "model_state_dict": model.state_dict(),
        "diffusion_state_dict": diffusion.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "metrics": metrics,
    }

    torch.save(checkpoint, path)


def main():
    args = parse_args()

    if args.epochs < 1:
        raise ValueError("--epochs must be positive.")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")

    if args.samples_per_epoch < 1:
        raise ValueError(
            "--samples-per-epoch must be positive."
        )

    set_seed(args.seed)

    device = resolve_device(args.device)

    if args.amp:
        raise ValueError(
            "AMP is disabled in this training script. "
            "Run without --amp for a stable FP32 baseline."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n=== M2 CONCAT + FiLM TRAINING ===")
    print("Device:", device)
    print("Output:", args.output_dir)
    print("Epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Samples per epoch:", args.samples_per_epoch)

    train_dataset = build_dataset(
        args=args,
        split="train",
        train_image_sampling=True,
    )

    val_dataset = build_dataset(
        args=args,
        split="val",
        train_image_sampling=False,
    )

    first_sample = train_dataset[0]

    speaker_dim = first_sample[
        "speaker_embedding"
    ].numel()

    image_dim = first_sample[
        "image_embedding"
    ].numel()

    if speaker_dim != 2048 or image_dim != 768:
        raise ValueError(
            "Expected 2048D Qwen speaker embeddings "
            "and 768D CLIP image embeddings. "
            f"Got {speaker_dim}D and {image_dim}D."
        )

    train_loader = build_train_loader(
        train_dataset,
        args,
    )

    val_loader = build_validation_loader(
        val_dataset,
        args,
    )

    mean_vector, speaker_scale = (
        compute_speaker_statistics(
            train_dataset,
            num_workers=args.num_workers,
        )
    )

    model = create_model(
        args=args,
        speaker_dim=speaker_dim,
        image_dim=image_dim,
    ).to(device)

    diffusion = create_diffusion(
        args=args,
        speaker_dim=speaker_dim,
        mean=mean_vector,
        scale=speaker_scale,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    config = make_config(
        args=args,
        speaker_dim=speaker_dim,
        image_dim=image_dim,
    )

    with (
        args.output_dir / "config.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            config,
            file,
            indent=2,
        )

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nModel parameters:", f"{parameter_count:,}")
    print("Speaker scale:", speaker_scale)
    print("Validation characters:", len(val_loader.dataset))

    history_path = args.output_dir / "history.csv"

    history_fields = [
        "epoch",
        "train_noise_mse",
        "val_correct_mse",
        "val_shuffled_mse",
        "val_unconditional_mse",
        "val_shuffle_gap",
        "val_unconditional_gap",
    ]

    best_validation_loss = float("inf")

    with history_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as history_file:
        writer = csv.DictWriter(
            history_file,
            fieldnames=history_fields,
        )

        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model=model,
                diffusion=diffusion,
                loader=train_loader,
                optimizer=optimizer,
                device=device,
                grad_clip=args.grad_clip,
                use_amp=False,
            )

            validation = validate_one_epoch(
                model=model,
                diffusion=diffusion,
                loader=val_loader,
                device=device,
                seed=args.seed + 10000,
            )

            metrics = {
                "train_noise_mse": train_loss,
                "val_correct_mse": validation["correct"],
                "val_shuffled_mse": validation["shuffled"],
                "val_unconditional_mse": validation["unconditional"],
                "val_shuffle_gap": validation["shuffle_gap"],
                "val_unconditional_gap": (
                    validation["unconditional_gap"]
                ),
            }

            writer.writerow({
                "epoch": epoch,
                **metrics,
            })

            history_file.flush()

            save_checkpoint(
                path=args.output_dir / "last.pt",
                epoch=epoch,
                model=model,
                diffusion=diffusion,
                optimizer=optimizer,
                config=config,
                metrics=metrics,
            )

            if (
                validation["correct"]
                < best_validation_loss
            ):
                best_validation_loss = validation["correct"]

                save_checkpoint(
                    path=args.output_dir / "best.pt",
                    epoch=epoch,
                    model=model,
                    diffusion=diffusion,
                    optimizer=optimizer,
                    config=config,
                    metrics=metrics,
                )

            print(
                f"\nEpoch {epoch:02d}/{args.epochs:02d}"
                f" | Train MSE: {train_loss:.6f}"
                f" | Val MSE: {validation['correct']:.6f}"
                f" | Shuffle Gap: "
                f"{validation['shuffle_gap']:+.6f}"
                f" | Uncond Gap: "
                f"{validation['unconditional_gap']:+.6f}",
                flush=True,
            )

    print("\n=== TRAINING COMPLETE ===")
    print("Best validation MSE:", f"{best_validation_loss:.6f}")
    print("Best checkpoint:", args.output_dir / "best.pt")
    print("Last checkpoint:", args.output_dir / "last.pt")
    print("Training history:", history_path)


if __name__ == "__main__":
    main()
