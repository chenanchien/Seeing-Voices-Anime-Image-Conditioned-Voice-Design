
"""Train the M1 V2 image-to-speaker embedding mapper."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.methods.data.embedding_dataset import EmbeddingDataset
from src.methods.m1.model import M1Mapper
from src.methods.losses.actor_aware_infonce import ActorAwareInfoNCE
from src.methods.losses.cosine import CosineRegressionLoss
from src.methods.m1.trainer import train_one_epoch, validate


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG = (
    ROOT / "src" / "methods" / "config" / "m1_v2.yaml"
)


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train the M1 V2 image-to-speaker mapper."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the M1 V2 YAML configuration.",
    )

    return parser.parse_args()


def load_config(path):
    """Load the experiment configuration from YAML."""
    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid YAML configuration.")

    return config


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(config):
    """Select the training device."""
    requested = config.get("device", "auto")

    if requested == "auto":
        requested = (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    return device


def build_dataloaders(config):
    """Build training and validation data loaders."""
    data_config = config["data"]
    training_config = config["training"]
    eval_config = config["evaluation"]

    data_root = Path(data_config["root"])

    if not data_root.is_absolute():
        data_root = ROOT / data_root

    train_dataset = EmbeddingDataset(
        root=data_root,
        split="train",
        games="all",
        encoder=data_config["image_encoder"],
    )

    val_dataset = EmbeddingDataset(
        root=data_root,
        split="val",
        games="all",
        encoder=data_config["image_encoder"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config["batch_size"],
        shuffle=True,
        num_workers=training_config["num_workers"],
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_config["batch_size"],
        shuffle=False,
        num_workers=training_config["num_workers"],
    )

    print("Train characters:", len(train_dataset))
    print("Val characters:", len(val_dataset))

    return train_loader, val_loader


def inspect_dataset(train_loader, config):
    """Verify embedding shapes and inspect target magnitude."""
    batch = next(iter(train_loader), None)

    if batch is None:
        raise ValueError("Training dataset is empty.")

    images = batch["image_embedding"].float()
    targets = batch["voice_prototype"].float()

    model_config = config["model"]

    if images.ndim != 2 or images.shape[-1] != model_config["input_dim"]:
        raise ValueError(
            f"Unexpected image embedding shape: {tuple(images.shape)}"
        )

    if targets.ndim != 2 or targets.shape[-1] != model_config["output_dim"]:
        raise ValueError(
            f"Unexpected speaker embedding shape: {tuple(targets.shape)}"
        )

    if not torch.isfinite(images).all():
        raise ValueError("Image embeddings contain NaN or Inf.")

    if not torch.isfinite(targets).all():
        raise ValueError("Speaker embeddings contain NaN or Inf.")

    target_norms = targets.norm(dim=-1)

    print("\n=== DATASET CHECK ===")
    print("Image shape:", tuple(images.shape))
    print("Speaker shape:", tuple(targets.shape))
    print(f"Sample target norm: {target_norms.mean().item():.4f}")
    print(f"Target norm min: {target_norms.min().item():.4f}")
    print(f"Target norm max: {target_norms.max().item():.4f}")

    # A normalized target cannot teach the model native Qwen magnitude.
    if torch.allclose(
        target_norms,
        torch.ones_like(target_norms),
        rtol=0.01,
        atol=0.01,
    ):
        raise ValueError(
            "Speaker targets appear L2-normalized to unit length. "
            "M1 V2 requires raw Qwen speaker embeddings."
        )

    if torch.any(target_norms < 1e-8):
        raise ValueError(
            "Dataset contains zero-norm speaker embeddings."
        )

    print("Target magnitude check passed.\n")


def build_model(config, device):
    """Build the M1 speaker embedding mapper."""
    model_config = config["model"]

    if model_config["normalize_output"]:
        raise ValueError(
            "M1 V2 requires normalize_output: false "
            "to preserve raw speaker embedding magnitude."
        )

    model = M1Mapper(
        input_dim=model_config["input_dim"],
        hidden_dim=model_config["hidden_dim"],
        output_dim=model_config["output_dim"],
        normalize_output=model_config["normalize_output"],
    )

    return model.to(device)


def build_optimizer(model, config):
    """Build the model optimizer."""
    optimizer_config = config["training"]["optimizer"]

    name = optimizer_config["name"].lower()

    if name != "adamw":
        raise ValueError(
            f"Unsupported optimizer: {name}"
        )

    return torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        weight_decay=optimizer_config["weight_decay"],
    )


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    config,
    train_metrics,
    val_metrics,
):
    """Save the training state and experiment metadata."""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        },
        path,
    )


def print_epoch_metrics(epoch, train_metrics, val_metrics):
    """Print training, validation, and magnitude metrics."""
    print(
        f"Epoch {epoch:03d} | "
        f"Train Loss: {train_metrics['loss']:.4f} | "
        f"InfoNCE: {train_metrics['infonce']:.4f} | "
        f"Cosine: {train_metrics['cosine']:.4f} | "
        f"MSE: {train_metrics['mse']:.4f}"
    )

    print(
        f"          | "
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val MSE: {val_metrics['mse']:.4f} | "
        f"Val Cos: {val_metrics['cosine']:.4f} | "
        f"R@1: {val_metrics['r1']:.4f} | "
        f"R@5: {val_metrics['r5']:.4f} | "
        f"MRR: {val_metrics['mrr']:.4f}"
    )

    print(
        f"          | "
        f"Pred Norm: {val_metrics['pred_norm']:.4f} | "
        f"Target Norm: {val_metrics['target_norm']:.4f} | "
        f"Norm Ratio: {val_metrics['norm_ratio']:.4f}"
    )


def main():
    args = parse_args()
    config = load_config(args.config)

    experiment_config = config["experiment"]
    training_config = config["training"]
    loss_config = config["loss"]

    set_seed(experiment_config["seed"])

    device = get_device(config)

    output_dir = Path(experiment_config["output_dir"])

    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir

    # Prevent accidental overwriting of the original M1 checkpoint.
    original_m1_dir = (ROOT / "outputs" / "m1").resolve()

    if output_dir.resolve() == original_m1_dir:
        raise ValueError(
            "M1 V2 must not overwrite outputs/m1. "
            "Choose a separate experiment output directory."
        )

    if any(
        (output_dir / name).exists()
        for name in ("best.pt", "last.pt", "best_retrieval.pt")
    ):
        raise FileExistsError(
            f"Existing checkpoints found in {output_dir}. "
            "Choose a new output directory for a fresh experiment."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== M1 V2 TRAINING ===")
    print("Experiment:", experiment_config["name"])
    print("Device:", device)
    print("Config:", args.config)
    print("Output:", output_dir)

    # Build datasets and data loaders.
    train_loader, val_loader = build_dataloaders(config)

    # Inspect dataset before training.
    inspect_dataset(train_loader, config)

    # Build the M1 mapper.
    model = build_model(config, device)

    model_config = config["model"]

    with torch.no_grad():
        sample = torch.zeros(
            1,
            model_config["input_dim"],
            device=device,
        )
        output = model(sample)

    expected_shape = (
        1,
        model_config["output_dim"],
    )

    if tuple(output.shape) != expected_shape:
        raise ValueError(
            f"Unexpected model output shape: {tuple(output.shape)}"
        )

    print("Model output shape:", tuple(output.shape))

    # Build loss functions.
    info_criterion = ActorAwareInfoNCE(
        temperature=loss_config["temperature"]
    )

    cosine_criterion = CosineRegressionLoss()

    lambda_cosine = loss_config["lambda_cosine"]
    lambda_mse = loss_config["lambda_mse"]

    print("\n=== LOSS CONFIGURATION ===")
    print("InfoNCE temperature:", loss_config["temperature"])
    print("Lambda cosine:", lambda_cosine)
    print("Lambda MSE:", lambda_mse)

    optimizer = build_optimizer(model, config)

    # Configure early stopping.
    early_config = training_config["early_stopping"]

    early_enabled = early_config["enabled"]
    patience = early_config["patience"]
    monitor = early_config["monitor"]
    mode = early_config["mode"]

    if mode not in {"min", "max"}:
        raise ValueError(
            "Early stopping mode must be min or max."
        )

    metric_name = monitor.removeprefix("val_")

    best_metric = (
        float("-inf") if mode == "max" else float("inf")
    )

    best_mrr = float("-inf")
    best_epoch = 0
    epochs_without_improvement = 0

    checkpoint_config = training_config["checkpoint"]

    # Run the training loop.
    for epoch in range(1, training_config["epochs"] + 1):

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            info_criterion=info_criterion,
            cosine_criterion=cosine_criterion,
            device=device,
            lambda_cosine=lambda_cosine,
            lambda_mse=lambda_mse,
            max_grad_norm=training_config["max_grad_norm"],
        )

        val_metrics = validate(
            model=model,
            loader=val_loader,
            device=device,
            info_criterion=info_criterion,
            cosine_criterion=cosine_criterion,
            lambda_cosine=lambda_cosine,
            lambda_mse=lambda_mse,
        )

        if metric_name not in val_metrics:
            raise KeyError(
                f"Early stopping metric '{metric_name}' "
                f"not found. Available metrics: "
                f"{list(val_metrics.keys())}"
            )

        current_metric = val_metrics[metric_name]
        current_mrr = val_metrics["mrr"]

        print_epoch_metrics(
            epoch=epoch,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
        )

        # Save the latest checkpoint.
        if checkpoint_config["save_last"]:
            save_checkpoint(
                output_dir / "last.pt",
                model,
                optimizer,
                epoch,
                config,
                train_metrics,
                val_metrics,
            )

        # Check whether the monitored metric improved.
        improved = (
            current_metric > best_metric
            if mode == "max"
            else current_metric < best_metric
        )

        if improved:
            best_metric = current_metric
            best_epoch = epoch
            epochs_without_improvement = 0

            if checkpoint_config["save_best"]:
                save_checkpoint(
                    output_dir / "best.pt",
                    model,
                    optimizer,
                    epoch,
                    config,
                    train_metrics,
                    val_metrics,
                )
        else:
            epochs_without_improvement += 1

        # Save a separate best retrieval checkpoint.
        if current_mrr > best_mrr:
            best_mrr = current_mrr

            if checkpoint_config["save_best"]:
                save_checkpoint(
                    output_dir / "best_retrieval.pt",
                    model,
                    optimizer,
                    epoch,
                    config,
                    train_metrics,
                    val_metrics,
                )

        # Stop training if validation performance stagnates.
        if (
            early_enabled
            and epochs_without_improvement >= patience
        ):
            print(
                f"\nEarly stopping at epoch {epoch}. "
                f"Best epoch: {best_epoch}"
            )
            break

    print("\n=== TRAINING COMPLETE ===")
    print("Best epoch:", best_epoch)
    print(f"Best {monitor}: {best_metric:.4f}")
    print(f"Best validation MRR: {best_mrr:.4f}")
    print("Checkpoints:", output_dir)


if __name__ == "__main__":
    main()
