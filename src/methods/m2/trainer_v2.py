
import csv
from contextlib import nullcontext
from pathlib import Path

import torch

from src.methods.m2.trainer import M2Trainer


class M2V2Trainer(M2Trainer):
    """Train M2 using image-aware conditional diffusion losses."""

    def __init__(
        self,
        model,
        diffusion,
        objective,
        train_loader,
        val_loader,
        config,
        device,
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

    def _run_epoch(self, loader, training: bool):
        """Run one epoch and aggregate individual objective metrics."""
        self.model.train(training)

        metric_names = [
            "total",
            "noise",
            "cosine",
            "ranking",
            "ranking_gap",
        ]

        totals = {name: 0.0 for name in metric_names}
        total_samples = 0
        total_valid_pairs = 0

        context = nullcontext() if training else torch.no_grad()

        with context:
            for batch in loader:
                images, speakers = self._move_batch(batch)
                character_ids = list(batch["character_id"])

                if training:
                    self.optimizer.zero_grad(set_to_none=True)

                losses = self.objective(
                    model=self.model,
                    diffusion=self.diffusion,
                    speaker_embedding=speakers,
                    image_embedding=images,
                    character_ids=character_ids,
                )

                if not torch.isfinite(losses["total"]):
                    raise RuntimeError("Non-finite M2 V2 loss.")

                if training:
                    losses["total"].backward()

                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.grad_clip_norm,
                        error_if_nonfinite=True,
                    )

                    self.optimizer.step()

                batch_size = speakers.shape[0]
                total_samples += batch_size
                total_valid_pairs += int(
                    losses["valid_pairs"].item()
                )

                for name in metric_names:
                    totals[name] += (
                        losses[name].detach().item() * batch_size
                    )

        if total_samples == 0:
            raise RuntimeError("No samples were processed.")

        result = {
            name: value / total_samples
            for name, value in totals.items()
        }

        result["valid_pairs"] = total_valid_pairs
        return result

    def validate_v2(self):
        """Evaluate with repeatable noise and timestep sampling."""
        seed = int(self.config["training"]["seed"])

        devices = (
            [self.device.index or torch.cuda.current_device()]
            if self.device.type == "cuda"
            else []
        )

        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(seed)

            if self.device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            return self._run_epoch(
                self.val_loader,
                training=False,
            )

    @torch.inference_mode()
    def diagnose_timesteps(self, repeats: int = 5):
        """Evaluate noise prediction across diffusion timesteps."""
        self.model.eval()

        batch = next(iter(self.val_loader))
        images, speakers = self._move_batch(batch)

        results = self.diffusion.evaluate_noise_by_timestep(
            model=self.model,
            speaker_embedding=speakers,
            image_embedding=images,
            repeats=repeats,
        )

        print("\n=== TIMESTEP-WISE NOISE DIAGNOSTICS ===")
        print(
            f"{'t':>5} "
            f"{'MSE':>10} "
            f"{'Zero MSE':>10} "
            f"{'Pred Norm':>12} "
            f"{'Target Norm':>12} "
            f"{'X0 Cosine':>12}"
        )

        for t, metrics in results.items():
            print(
                f"{t:5d} "
                f"{metrics['noise_mse']:10.4f} "
                f"{metrics['zero_mse']:10.4f} "
                f"{metrics['pred_noise_norm']:12.4f} "
                f"{metrics['target_noise_norm']:12.4f} "
                f"{metrics['x0_cosine']:12.4f}"
            )

        return results

    def fit(self):
        """Train V2 and save the best checkpoint by validation noise MSE."""
        history_path = self.output_dir / "history.csv"

        fields = [
            "epoch",
            "train_total",
            "train_noise",
            "train_cosine",
            "train_ranking",
            "train_ranking_gap",
            "val_total",
            "val_noise",
            "val_cosine",
            "val_ranking",
            "val_ranking_gap",
            "learning_rate",
        ]

        with history_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            csv.writer(file).writerow(fields)

        epochs = int(self.config["training"]["epochs"])

        for epoch in range(1, epochs + 1):
            train_metrics = self._run_epoch(
                self.train_loader,
                training=True,
            )

            val_metrics = self.validate_v2()

            # Noise MSE is the primary DDPM validation criterion.
            val_selection_loss = val_metrics["noise"]

            if val_selection_loss < self.best_val_loss:
                self.best_val_loss = val_selection_loss
                self.save_checkpoint(epoch, "best.pt")

            self.scheduler.step()
            self.save_checkpoint(epoch, "last.pt")

            learning_rate = self.optimizer.param_groups[0]["lr"]

            row = [
                epoch,
                *[
                    train_metrics[name]
                    for name in [
                        "total",
                        "noise",
                        "cosine",
                        "ranking",
                        "ranking_gap",
                    ]
                ],
                *[
                    val_metrics[name]
                    for name in [
                        "total",
                        "noise",
                        "cosine",
                        "ranking",
                        "ranking_gap",
                    ]
                ],
                learning_rate,
            ]

            with history_path.open(
                "a", newline="", encoding="utf-8"
            ) as file:
                csv.writer(file).writerow(row)

            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"train_noise={train_metrics['noise']:.5f} | "
                f"val_noise={val_metrics['noise']:.5f} | "
                f"train_rank={train_metrics['ranking']:.5f} | "
                f"val_gap={val_metrics['ranking_gap']:+.5f} | "
                f"best={self.best_val_loss:.5f}",
                flush=True,
            )
