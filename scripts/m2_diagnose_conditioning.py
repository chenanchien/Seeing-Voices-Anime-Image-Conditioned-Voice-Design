
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.inference import load_m2


def parse_args():
    """Parse conditioning sensitivity diagnostic arguments."""
    parser = argparse.ArgumentParser(
        description="Diagnose M2 image conditioning sensitivity."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "outputs/m2/m2-v4-mean-centered/best.pt"
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=32,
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


def collect_samples(dataset, limit):
    """
    Select one speaker embedding and one image embedding
    for each character.
    """
    records_by_character = defaultdict(list)

    for record in dataset.records:
        records_by_character[record["char_uid"]].append(record)

    character_ids = sorted(records_by_character.keys())[:limit]

    if len(character_ids) < 2:
        raise ValueError("At least two characters are required.")

    images = []
    speakers = []

    for char_uid in character_ids:
        record = records_by_character[char_uid][0]

        image_vectors = np.asarray(
            dataset.images[char_uid],
            dtype=np.float32,
        )

        image_embedding = image_vectors.mean(axis=0)

        speaker_embedding = dataset.voice_embeddings[
            record["game"]
        ][record["embedding_index"]]

        images.append(
            np.asarray(image_embedding, dtype=np.float32)
        )
        speakers.append(
            np.asarray(speaker_embedding, dtype=np.float32)
        )

    return (
        character_ids,
        torch.from_numpy(np.stack(images)),
        torch.from_numpy(np.stack(speakers)),
    )


@torch.inference_mode()
def inspect_condition_embeddings(model, images, timesteps):
    """Measure timestep and image conditioning magnitudes."""
    time_condition = model.time_embedding(timesteps)
    image_condition = model.image_projection(images)

    time_norm = time_condition.norm(dim=-1).mean().item()
    image_norm = image_condition.norm(dim=-1).mean().item()

    print("\n=== CONDITION EMBEDDING NORMS ===")
    print(f"Time condition norm:  {time_norm:.6f}")
    print(f"Image condition norm: {image_norm:.6f}")
    print(
        "Image / Time ratio:  "
        f"{image_norm / max(time_norm, 1e-8):.6f}"
    )

    return time_condition, image_condition


@torch.inference_mode()
def inspect_film(model, time_condition, image_condition):
    """Measure how image conditioning changes FiLM parameters."""
    correct_condition = time_condition + image_condition

    shifted_images = image_condition.roll(shifts=1, dims=0)
    shuffled_condition = time_condition + shifted_images

    print("\n=== FILM MODULATION SENSITIVITY ===")

    print(
        f"{'Block':<8}"
        f"{'Scale Norm':>14}"
        f"{'Shift Norm':>14}"
        f"{'Scale Delta':>14}"
        f"{'Shift Delta':>14}"
    )

    for index, block in enumerate(model.blocks):
        correct_modulation = block.modulation(
            correct_condition
        )

        shuffled_modulation = block.modulation(
            shuffled_condition
        )

        correct_scale, correct_shift = (
            correct_modulation.chunk(2, dim=-1)
        )

        shuffled_scale, shuffled_shift = (
            shuffled_modulation.chunk(2, dim=-1)
        )

        scale_norm = (
            correct_scale.norm(dim=-1).mean().item()
        )

        shift_norm = (
            correct_shift.norm(dim=-1).mean().item()
        )

        scale_delta = (
            (correct_scale - shuffled_scale)
            .norm(dim=-1)
            .mean()
            .item()
        )

        shift_delta = (
            (correct_shift - shuffled_shift)
            .norm(dim=-1)
            .mean()
            .item()
        )

        print(
            f"{index + 1:<8}"
            f"{scale_norm:>14.6f}"
            f"{shift_norm:>14.6f}"
            f"{scale_delta:>14.6f}"
            f"{shift_delta:>14.6f}"
        )


@torch.inference_mode()
def diagnose_timesteps(model, diffusion, images, speakers):
    """
    Compare noise predictions with identical x_t and timesteps
    but different image conditions.
    """
    device = next(model.parameters()).device

    images = images.to(device)
    speakers = speakers.to(device)

    shuffled_images = images.roll(shifts=1, dims=0)

    x0 = diffusion.normalize_speaker(speakers)

    timesteps_to_test = [100, 300, 500, 700, 900]

    print("\n=== NOISE PREDICTION SENSITIVITY ===")

    print(
        f"{'t':>5}"
        f"{'Correct MSE':>14}"
        f"{'Shuffled MSE':>15}"
        f"{'Uncond MSE':>13}"
        f"{'Pred Delta %':>15}"
        f"{'MSE Gap':>13}"
    )

    for timestep in timesteps_to_test:
        t = torch.full(
            (len(speakers),),
            timestep,
            device=device,
            dtype=torch.long,
        )

        x_t, target_noise = diffusion.q_sample(
            x_0=x0,
            timesteps=t,
        )

        correct_noise = model(
            x_t=x_t,
            timesteps=t,
            image_embedding=images,
        )

        shuffled_noise = model(
            x_t=x_t,
            timesteps=t,
            image_embedding=shuffled_images,
        )

        unconditional_noise = model(
            x_t=x_t,
            timesteps=t,
            image_embedding=images,
            force_unconditional=True,
        )

        correct_mse = F.mse_loss(
            correct_noise,
            target_noise,
        ).item()

        shuffled_mse = F.mse_loss(
            shuffled_noise,
            target_noise,
        ).item()

        unconditional_mse = F.mse_loss(
            unconditional_noise,
            target_noise,
        ).item()

        prediction_delta = (
            (correct_noise - shuffled_noise)
            .norm(dim=-1)
            .mean()
        )

        prediction_norm = (
            correct_noise.norm(dim=-1).mean()
        )

        relative_delta = (
            prediction_delta
            / prediction_norm.clamp_min(1e-8)
            * 100.0
        ).item()

        mse_gap = shuffled_mse - correct_mse

        print(
            f"{timestep:>5}"
            f"{correct_mse:>14.6f}"
            f"{shuffled_mse:>15.6f}"
            f"{unconditional_mse:>13.6f}"
            f"{relative_delta:>14.4f}%"
            f"{mse_gap:>13.7f}"
        )

    print("\nInterpretation:")
    print("- Positive MSE Gap: correct images predict noise better.")
    print("- Near-zero Pred Delta: swapping images barely changes output.")
    print("- Similar MSE values: limited evidence of useful conditioning.")


def main():
    args = parse_args()

    if args.limit < 2:
        raise ValueError("--limit must be at least 2.")

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, diffusion, checkpoint = load_m2(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    model.eval()
    diffusion.eval()

    config = checkpoint["config"]

    dataset = DiffusionDataset(
        root=args.root,
        split=args.split,
        encoder=config["data"]["encoder"],
        single_voice_only=config["data"]["single_voice_only"],
        train_image_sampling=False,
    )

    character_ids, images, speakers = collect_samples(
        dataset=dataset,
        limit=args.limit,
    )

    device = next(model.parameters()).device
    images = images.to(device)
    speakers = speakers.to(device)

    print("\n=== M2 CONDITIONING DIAGNOSIS ===")
    print("Checkpoint:", args.checkpoint)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Device:", device)
    print("Split:", args.split)
    print("Characters:", len(character_ids))
    print(
        "Speaker mean norm:",
        diffusion.speaker_mean.norm().item(),
    )
    print(
        "Speaker scale:",
        diffusion.speaker_scale.item(),
    )

    representative_t = torch.full(
        (len(images),),
        500,
        dtype=torch.long,
        device=device,
    )

    time_condition, image_condition = (
        inspect_condition_embeddings(
            model=model,
            images=images,
            timesteps=representative_t,
        )
    )

    inspect_film(
        model=model,
        time_condition=time_condition,
        image_condition=image_condition,
    )

    diagnose_timesteps(
        model=model,
        diffusion=diffusion,
        images=images,
        speakers=speakers,
    )


if __name__ == "__main__":
    main()
