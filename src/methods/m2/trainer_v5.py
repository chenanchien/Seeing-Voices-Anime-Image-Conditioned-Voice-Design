
import csv
from contextlib import nullcontext
from pathlib import Path

import torch

from src.methods.m2.trainer import M2Trainer


class M2V5Trainer(M2Trainer):
    """
    Train M2 with image-conditioned speaker identity objectives.

    Supports:
        - DDPM noise prediction
        - Clip-level cosine alignment
        - Speaker contrastive alignment
        - Conditional ranking
        - Optional character prototype alignment
    """

    METRIC_NAMES = (
        "total",
        "noise",
        "reconstruction",
        "cosine",
        "contrastive",
        "ranking",
        "ranking_gap",
        "prototype",
    )

    def __init__(
        self,
        model,
        diffusion,
        objective,
        train_loader,
        val_loader,
        config: dict,
        device: torch.device,
        output_dir: Path,
    ):
        super().__init__(
            model=model,
            diffusion=diffusion,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            device=device,
            output_dir=output_dir,
        )

        self.objective = objective.to(device)

        self.use_prototypes = (
            float(
                config["objective"].get(
                    "lambda_prototype",
                    0.0,
                )
            )
            > 0.0
        )

        self.best_val_identity_gap = float("-inf")

    def _prepare_objective_inputs(
        self,
        batch: dict,
    ) -> dict:
        """Move tensors and prepare identity metadata."""
        images, speakers = self._move_batch(batch)

        character_ids = list(batch["character_id"])

        actor_ids = (
            list(batch["actor_id"])
            if "actor_id" in batch
            else None
        )

        speaker_prototype = None

        if self.use_prototypes:
            if "speaker_prototype" not in batch:
                raise KeyError(
                    "Prototype loss is enabled, but the "
                    "dataset does not return speaker_prototype."
                )

            speaker_prototype = batch[
                "speaker_prototype"
            ].to(
                device=self.device,
                dtype=torch.float32,
                non_blocking=True,
            )

        return {
            "model": self.model,
            "diffusion": self.diffusion,
            "speaker_embedding": speakers,
            "image_embedding": images,
            "character_ids": character_ids,
            "actor_ids": actor_ids,
            "speaker_prototype": speaker_prototype,
        }

    def _run_epoch(
        self,
        loader,
        training: bool,
    ) -> dict[str, float]:
        """Run one epoch and aggregate all V5 metrics."""
        self.model.train(training)
        self.diffusion.eval()
        self.objective.train(training)

        totals = {
            name: 0.0
            for name in self.METRIC_NAMES
        }

        total_samples = 0
        total_valid_pairs = 0

        context = (
            nullcontext()
            if training
            else torch.no_grad()
        )

        with context:
            for batch in loader:
                objective_inputs = (
                    self._prepare_objective_inputs(batch)
                )

                batch_size = objective_inputs[
                    "speaker_embedding"
                ].shape[0]

                if training:
                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                losses = self.objective(
                    **objective_inputs
                )

                if not torch.isfinite(
                    losses["total"]
                ):
                    raise RuntimeError(
                        "Non-finite M2 V5 total loss."
                    )

                if training:
                    losses["total"].backward()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.grad_clip_norm,
                        error_if_nonfinite=True,
                    )

                    self.optimizer.step()

                total_samples += batch_size

                total_valid_pairs += int(
                    losses["valid_pairs"].item()
                )

                for name in self.METRIC_NAMES:
                    value = losses[name].detach()

                    if not torch.isfinite(value):
                        raise RuntimeError(
                            f"Non-finite V5 metric: {name}"
                        )

                    totals[name] += (
                        value.item() * batch_size
                    )

        if total_samples == 0:
            raise RuntimeError(
                "No samples were processed."
            )

        result = {
            name: value / total_samples
            for name, value in totals.items()
        }

        result["valid_pairs"] = total_valid_pairs
        result["num_samples"] = total_samples

        return result

    def validate_v5(self) -> dict[str, float]:
        """
        Evaluate with reproducible noise and timestep sampling.

        The random state is restored after validation.
        """
        seed = int(
            self.config["training"]["seed"]
        )

        devices = (
            [
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            ]
            if self.device.type == "cuda"
            else []
        )

        with torch.random.fork_rng(
            devices=devices
        ):
            torch.manual_seed(seed)

            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            return self._run_epoch(
                self.val_loader,
                training=False,
            )

    def _write_history_header(
        self,
        history_path: Path,
    ) -> None:
        """Initialize the V5 training history file."""
        fields = (
            ["epoch"]
            + [
                f"train_{name}"
                for name in self.METRIC_NAMES
            ]
            + [
                f"val_{name}"
                for name in self.METRIC_NAMES
            ]
            + [
                "train_valid_pairs",
                "val_valid_pairs",
                "train_samples",
                "val_samples",
                "learning_rate",
                "best_val_total",
            ]
        )

        with history_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            csv.writer(file).writerow(fields)

    def _append_history(
        self,
        history_path: Path,
        epoch: int,
        train_metrics: dict,
        val_metrics: dict,
        learning_rate: float,
    ) -> None:
        """Append one training epoch to the history CSV."""
        row = (
            [epoch]
            + [
                train_metrics[name]
                for name in self.METRIC_NAMES
            ]
            + [
                val_metrics[name]
                for name in self.METRIC_NAMES
            ]
            + [
                train_metrics["valid_pairs"],
                val_metrics["valid_pairs"],
                train_metrics["num_samples"],
                val_metrics["num_samples"],
                learning_rate,
                self.best_val_loss,
            ]
        )

        with history_path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as file:
            csv.writer(file).writerow(row)

    def fit(self) -> None:
        """
        Train V5 and save checkpoints.

        The best checkpoint is selected by validation total loss.
        Validation noise and ranking gap are logged separately.
        """
        history_path = (
            self.output_dir / "history.csv"
        )

        self._write_history_header(
            history_path
        )

        epochs = int(
            self.config["training"]["epochs"]
        )

        for epoch in range(
            self.start_epoch,
            epochs + 1,
        ):
            train_metrics = self._run_epoch(
                self.train_loader,
                training=True,
            )

            val_metrics = self.validate_v5()

            val_selection_loss = (
                val_metrics["total"]
            )

            is_best = (
                val_selection_loss
                < self.best_val_loss
            )

            if is_best:
                self.best_val_loss = (
                    val_selection_loss
                )

            self.best_val_identity_gap = max(
                self.best_val_identity_gap,
                val_metrics["ranking_gap"],
            )

            self.scheduler.step()

            learning_rate = (
                self.optimizer.param_groups[0]["lr"]
            )

            if is_best:
                self.save_checkpoint(
                    epoch,
                    "best.pt",
                )

            self.save_checkpoint(
                epoch,
                "last.pt",
            )

            self._append_history(
                history_path=history_path,
                epoch=epoch,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                learning_rate=learning_rate,
            )

            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"train_total="
                f"{train_metrics['total']:.5f} | "
                f"val_total="
                f"{val_metrics['total']:.5f} | "
                f"val_noise="
                f"{val_metrics['noise']:.5f} | "
                f"val_contrast="
                f"{val_metrics['contrastive']:.5f} | "
                f"val_rank="
                f"{val_metrics['ranking']:.5f} | "
                f"val_gap="
                f"{val_metrics['ranking_gap']:+.5f} | "
                f"best="
                f"{self.best_val_loss:.5f}",
                flush=True,
            )
