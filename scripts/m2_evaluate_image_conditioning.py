
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.inference import load_m2, resolve_device


TIMESTEP_RANGES = {
    "low": (50, 200),
    "middle": (400, 600),
    "high": (800, 999),
}


def parse_args():
    """Parse arguments for the image conditioning ablation."""
    parser = argparse.ArgumentParser(
        description="Evaluate whether M2 uses CLIP image conditioning."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="val",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=128,
        help="Maximum number of distinct characters.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Independent noise draws per timestep range.",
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

    return parser.parse_args()


def select_one_clip_per_character(dataset, limit):
    """Select one deterministic utterance per character."""
    selected = []
    seen = set()

    for index, record in enumerate(dataset.records):
        uid = record["char_uid"]

        if uid in seen:
            continue

        seen.add(uid)
        selected.append(index)

        if limit > 0 and len(selected) >= limit:
            break

    if len(selected) < 2:
        raise ValueError(
            "At least two distinct characters are required."
        )

    return selected


@torch.inference_mode()
def evaluate_range(
    model,
    diffusion,
    loader,
    device,
    low_t,
    high_t,
    repeats,
):
    """Compare matched, shuffled, and unconditional noise prediction."""
    totals = {
        "correct": 0.0,
        "shuffled": 0.0,
        "unconditional": 0.0,
        "prediction_shift": 0.0,
    }

    total_samples = 0

    for repeat in range(repeats):
        for batch in loader:
            images = batch["image_embedding"].to(
                device=device,
                dtype=torch.float32,
            )

            speakers = batch["speaker_embedding"].to(
                device=device,
                dtype=torch.float32,
            )

            batch_size = speakers.shape[0]

            if batch_size < 2:
                continue

            x_0 = diffusion.normalize_speaker(speakers)

            timesteps = torch.randint(
                low=low_t,
                high=high_t + 1,
                size=(batch_size,),
                device=device,
            )

            target_noise = torch.randn_like(x_0)

            x_t, _ = diffusion.q_sample(
                x_0=x_0,
                timesteps=timesteps,
                noise=target_noise,
            )

            # Shift the image conditions among distinct characters.
            shuffled_images = torch.roll(
                images,
                shifts=1,
                dims=0,
            )

            predicted_correct = model(
                x_t=x_t,
                timesteps=timesteps,
                image_embedding=images,
            )

            predicted_shuffled = model(
                x_t=x_t,
                timesteps=timesteps,
                image_embedding=shuffled_images,
            )

            predicted_unconditional = model(
                x_t=x_t,
                timesteps=timesteps,
                image_embedding=images,
                force_unconditional=True,
            )

            correct_loss = F.mse_loss(
                predicted_correct,
                target_noise,
            )

            shuffled_loss = F.mse_loss(
                predicted_shuffled,
                target_noise,
            )

            unconditional_loss = F.mse_loss(
                predicted_unconditional,
                target_noise,
            )

            prediction_shift = (
                predicted_correct - predicted_shuffled
            ).square().mean()

            totals["correct"] += (
                correct_loss.item() * batch_size
            )

            totals["shuffled"] += (
                shuffled_loss.item() * batch_size
            )

            totals["unconditional"] += (
                unconditional_loss.item() * batch_size
            )

            totals["prediction_shift"] += (
                prediction_shift.item() * batch_size
            )

            total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("No evaluation samples were processed.")

    return {
        key: value / total_samples
        for key, value in totals.items()
    }


def main():
    args = parse_args()

    if args.limit < 0:
        raise ValueError("--limit must be >= 0.")

    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2.")

    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)

    model, diffusion, checkpoint = load_m2(
        args.checkpoint,
        device=device,
    )

    model.eval()
    diffusion.eval()

    data_config = checkpoint["config"]["data"]

    dataset = DiffusionDataset(
        root=Path(data_config["root"]),
        split=args.split,
        encoder=data_config["encoder"],
        single_voice_only=data_config["single_voice_only"],
        train_image_sampling=False,
    )

    selected_indices = select_one_clip_per_character(
        dataset,
        args.limit,
    )

    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
    )

    print("\n=== M2 IMAGE CONDITIONING ABLATION ===")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Split: {args.split}")
    print(f"Characters: {len(selected_indices)}")
    print(f"Repeats: {args.repeats}")
    print(f"Device: {device}")
    print()

    for name, (low_t, high_t) in TIMESTEP_RANGES.items():
        if low_t >= diffusion.num_timesteps:
            continue

        high_t = min(
            high_t,
            diffusion.num_timesteps - 1,
        )

        results = evaluate_range(
            model=model,
            diffusion=diffusion,
            loader=loader,
            device=device,
            low_t=low_t,
            high_t=high_t,
            repeats=args.repeats,
        )

        correct = results["correct"]
        shuffled = results["shuffled"]
        unconditional = results["unconditional"]

        shuffle_improvement = (
            (shuffled - correct)
            / max(shuffled, 1e-12)
            * 100.0
        )

        unconditional_improvement = (
            (unconditional - correct)
            / max(unconditional, 1e-12)
            * 100.0
        )

        print(f"[{name.upper()} NOISE: t={low_t}-{high_t}]")
        print(f"Correct MSE:       {correct:.6f}")
        print(f"Shuffled MSE:      {shuffled:.6f}")
        print(f"Unconditional MSE: {unconditional:.6f}")
        print(
            "Correct vs shuffled improvement: "
            f"{shuffle_improvement:+.2f}%"
        )
        print(
            "Correct vs unconditional improvement: "
            f"{unconditional_improvement:+.2f}%"
        )
        print(
            "Prediction sensitivity (MSE): "
            f"{results['prediction_shift']:.6f}"
        )
        print()


if __name__ == "__main__":
    main()
