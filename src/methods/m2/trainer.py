
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str) -> torch.device:
    """Select the requested training device."""
    if requested == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    device = torch.device(requested)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    return device


def compute_speaker_scale(dataset) -> float:
    """
    Compute character-balanced speaker RMS from training embeddings.

    This produces one global scalar. It does not normalize each
    speaker embedding independently.
    """
    character_to_indices = {}

    for record in dataset.records:
        character_to_indices.setdefault(
            record["char_uid"], []
        ).append(
            (record["game"], record["embedding_index"])
        )

    if not character_to_indices:
        raise ValueError("No training characters available.")

    total_mean_square = 0.0

    for indices in character_to_indices.values():
        character_mean_square = 0.0

        for game, embedding_index in indices:
            embedding = dataset.voice_embeddings[game][
                embedding_index
            ].astype(np.float32)

            if not np.isfinite(embedding).all():
                raise ValueError("Non-finite speaker embedding.")

            character_mean_square += float(
                np.mean(
                    np.square(embedding, dtype=np.float64)
                )
            )

        character_mean_square /= len(indices)
        total_mean_square += character_mean_square

    total_mean_square /= len(character_to_indices)
    scale = float(np.sqrt(total_mean_square))

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid speaker scale.")

    return scale


def create_train_loader(dataset, config: dict, seed: int):
    """Create a character-balanced or ordinary training DataLoader."""
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])

    if not dataset.records:
        raise ValueError("Training dataset is empty.")

    if config["character_balanced"]:
        counts = Counter(
            record["char_uid"] for record in dataset.records
        )

        weights = torch.tensor(
            [
                1.0 / counts[record["char_uid"]]
                for record in dataset.records
            ],
            dtype=torch.double,
        )

        generator = torch.Generator().manual_seed(seed)

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=int(config["samples_per_epoch"]),
            replacement=True,
            generator=generator,
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    generator = torch.Generator().manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def create_val_loader(dataset, config: dict):
    """Create a deterministic validation DataLoader."""
    val_data = dataset

    if config["val_one_clip_per_character"]:
        first_index = {}

        for index, record in enumerate(dataset.records):
            first_index.setdefault(record["char_uid"], index)

        indices = [
            first_index[uid]
            for uid in sorted(first_index)
        ]

        val_data = Subset(dataset, indices)

    return DataLoader(
        val_data,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )


class M2Trainer:
    """Train and validate an image-conditioned Qwen speaker DDPM."""

    def __init__(
        self,
        model,
        diffusion,
        train_loader,
        val_loader,
        config: dict,
        device: torch.device,
        output_dir: Path,
    ):
        self.model = model.to(device)
        self.diffusion = diffusion.to(device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.config = config
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        training = config["training"]

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
        )

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=int(training["epochs"]),
        )

        self.grad_clip_norm = float(
            training["grad_clip_norm"]
        )

        self.best_val_loss = float("inf")
        self.start_epoch = 1

    def _move_batch(self, batch):
        """Move image and speaker embeddings to the training device."""
        images = batch["image_embedding"].to(
            self.device,
            dtype=torch.float32,
            non_blocking=True,
        )

        speakers = batch["speaker_embedding"].to(
            self.device,
            dtype=torch.float32,
            non_blocking=True,
        )

        return images, speakers

    def train_epoch(self):
        """Run one training epoch."""
        self.model.train()

        total_loss = 0.0
        total_samples = 0

        for batch in self.train_loader:
            images, speakers = self._move_batch(batch)

            self.optimizer.zero_grad(set_to_none=True)

            loss = self.diffusion.training_loss(
                model=self.model,
                speaker_embedding=speakers,
                image_embedding=images,
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.grad_clip_norm,
                error_if_nonfinite=True,
            )

            self.optimizer.step()

            batch_size = speakers.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        return total_loss / max(total_samples, 1)

    @torch.no_grad()
    def validate(self, epoch: int):
        """Evaluate with reproducible random timesteps and noise."""
        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        # Keep validation noise and timesteps identical each epoch.
        devices = (
            [self.device.index or torch.cuda.current_device()]
            if self.device.type == "cuda"
            else []
        )

        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(self.config["training"]["seed"]))

            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(
                    int(self.config["training"]["seed"])
                )

            for batch in self.val_loader:
                images, speakers = self._move_batch(batch)

                loss = self.diffusion.training_loss(
                    model=self.model,
                    speaker_embedding=speakers,
                    image_embedding=images,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite validation loss.")

                batch_size = speakers.shape[0]
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        return total_loss / max(total_samples, 1)

    def save_checkpoint(self, epoch: int, filename: str):
        """Save model, diffusion settings, optimizer, and scheduler."""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "diffusion_state_dict": self.diffusion.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
        }

        destination = self.output_dir / filename
        temporary = self.output_dir / (filename + ".tmp")

        torch.save(checkpoint, temporary)
        temporary.replace(destination)

    def fit(self):
        """Train the DDPM and retain the best validation checkpoint."""
        history_path = self.output_dir / "history.csv"

        with history_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow([
                "epoch",
                "train_loss",
                "val_loss",
                "learning_rate",
            ])

        epochs = int(self.config["training"]["epochs"])

        for epoch in range(self.start_epoch, epochs + 1):
            train_loss = self.train_epoch()
            val_loss = self.validate(epoch)

            self.scheduler.step()

            lr = self.optimizer.param_groups[0]["lr"]

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, "best.pt")

            self.save_checkpoint(epoch, "last.pt")

            with history_path.open(
                "a", newline="", encoding="utf-8"
            ) as file:
                writer = csv.writer(file)
                writer.writerow([
                    epoch,
                    train_loss,
                    val_loss,
                    lr,
                ])

            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"train={train_loss:.6f} | "
                f"val={val_loss:.6f} | "
                f"lr={lr:.2e} | "
                f"best={self.best_val_loss:.6f}",
                flush=True,
            )
