
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.inference import load_m2


def parse_args():
    """Parse M2 image conditioning evaluation arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate M2 image conditioning with paired noise."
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
        default=12,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--x0-max-norm",
        type=float,
        default=50.0,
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


def set_sampling_seed(seed):
    """Reset RNG so sampling branches use identical noise."""
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_similarity(a, b):
    """Return per-sample cosine similarity."""
    return F.cosine_similarity(a, b, dim=-1)


def summarize(values):
    """Return mean and standard deviation."""
    values = torch.as_tensor(values).float()

    return (
        values.mean().item(),
        values.std(unbiased=False).item(),
    )


def collect_character_data(dataset, limit):
    """
    Collect one image representation and one mean speaker
    embedding per character.

    All usable clip embeddings for a selected character are
    averaged into a reference speaker prototype.
    """
    character_records = defaultdict(list)

    for record in dataset.records:
        character_records[record["char_uid"]].append(record)

    character_ids = sorted(character_records.keys())

    if limit is not None:
        character_ids = character_ids[:limit]

    if len(character_ids) < 2:
        raise ValueError(
            "At least two characters are required for image shuffling."
        )

    image_embeddings = []
    oracle_embeddings = []

    for char_uid in character_ids:
        records = character_records[char_uid]

        image_vectors = np.asarray(
            dataset.images[char_uid],
            dtype=np.float32,
        )

        image_embedding = image_vectors.mean(axis=0)

        voice_vectors = []

        for record in records:
            voice_vector = dataset.voice_embeddings[
                record["game"]
            ][record["embedding_index"]]

            voice_vectors.append(
                np.asarray(voice_vector, dtype=np.float32)
            )

        oracle_embedding = np.stack(
            voice_vectors,
            axis=0,
        ).mean(axis=0)

        image_embeddings.append(image_embedding)
        oracle_embeddings.append(oracle_embedding)

    images = torch.from_numpy(
        np.stack(image_embeddings).astype(np.float32)
    )

    oracles = torch.from_numpy(
        np.stack(oracle_embeddings).astype(np.float32)
    )

    return character_ids, images, oracles


@torch.inference_mode()
def generate_paired(
    model,
    diffusion,
    images,
    shuffled_images,
    batch_size,
    cfg_scale,
    x0_max_norm,
    seed,
):
    """
    Generate correct, shuffled, and unconditional samples.

    All three branches use the same random seed and therefore
    identical initial and reverse-process random draws.
    """
    results = {
        "correct": [],
        "shuffled": [],
        "unconditional": [],
    }

    device = next(model.parameters()).device

    for start in range(0, len(images), batch_size):
        end = min(start + batch_size, len(images))

        correct_batch = images[start:end].to(device)
        shuffled_batch = shuffled_images[start:end].to(device)

        batch_seed = seed + start

        print(
            f"\n=== GENERATING CHARACTERS "
            f"{start + 1}-{end}/{len(images)} ===",
            flush=True,
        )

        set_sampling_seed(batch_seed)

        correct = diffusion.sample(
            model=model,
            image_embedding=correct_batch,
            cfg_scale=cfg_scale,
            x0_max_norm=x0_max_norm,
        )

        set_sampling_seed(batch_seed)

        shuffled = diffusion.sample(
            model=model,
            image_embedding=shuffled_batch,
            cfg_scale=cfg_scale,
            x0_max_norm=x0_max_norm,
        )

        set_sampling_seed(batch_seed)

        unconditional = diffusion.sample(
            model=model,
            image_embedding=correct_batch,
            cfg_scale=0.0,
            x0_max_norm=x0_max_norm,
        )

        results["correct"].append(correct.cpu())
        results["shuffled"].append(shuffled.cpu())
        results["unconditional"].append(
            unconditional.cpu()
        )

    return {
        name: torch.cat(chunks, dim=0)
        for name, chunks in results.items()
    }


def evaluate(
    character_ids,
    predictions,
    oracles,
    speaker_mean,
):
    """Compare condition alignment and generated speaker diversity."""
    oracles = oracles.float()
    speaker_mean = speaker_mean.float()

    oracle_centered = oracles - speaker_mean

    metrics = {}

    for name, generated in predictions.items():
        generated = generated.float()
        generated_centered = generated - speaker_mean

        raw_cosine = cosine_similarity(
            generated,
            oracles,
        )

        centered_cosine = cosine_similarity(
            generated_centered,
            oracle_centered,
        )

        metrics[name] = {
            "raw_cosine": raw_cosine,
            "centered_cosine": centered_cosine,
            "norm": generated.norm(dim=-1),
            "centered_norm": generated_centered.norm(dim=-1),
        }

    correct = predictions["correct"]
    shuffled = predictions["shuffled"]
    unconditional = predictions["unconditional"]

    correct_centered = correct - speaker_mean
    shuffled_centered = shuffled - speaker_mean
    unconditional_centered = unconditional - speaker_mean

    condition_effect = cosine_similarity(
        correct_centered,
        shuffled_centered,
    )

    unconditional_effect = cosine_similarity(
        correct_centered,
        unconditional_centered,
    )

    correct_scores = metrics["correct"]["centered_cosine"]
    shuffled_scores = metrics["shuffled"]["centered_cosine"]
    unconditional_scores = metrics[
        "unconditional"
    ]["centered_cosine"]

    correct_minus_shuffled = (
        correct_scores - shuffled_scores
    )

    correct_minus_unconditional = (
        correct_scores - unconditional_scores
    )

    print("\n=== M2 IMAGE CONDITIONING ABLATION ===")
    print("Characters:", len(character_ids))

    print(
        "\n"
        f"{'Condition':<16}"
        f"{'Raw Cosine':>14}"
        f"{'Centered Cos':>16}"
        f"{'Raw Norm':>14}"
        f"{'Residual Norm':>16}"
    )

    for name in [
        "correct",
        "shuffled",
        "unconditional",
    ]:
        result = metrics[name]

        raw_mean, _ = summarize(
            result["raw_cosine"]
        )

        centered_mean, _ = summarize(
            result["centered_cosine"]
        )

        norm_mean, _ = summarize(
            result["norm"]
        )

        centered_norm_mean, _ = summarize(
            result["centered_norm"]
        )

        print(
            f"{name:<16}"
            f"{raw_mean:>14.5f}"
            f"{centered_mean:>16.5f}"
            f"{norm_mean:>14.4f}"
            f"{centered_norm_mean:>16.4f}"
        )

    print("\n=== CONDITIONING EFFECT ===")

    print(
        "Correct - Shuffled centered cosine:",
        f"{correct_minus_shuffled.mean().item():+.6f}",
    )

    print(
        "Correct - Unconditional centered cosine:",
        f"{correct_minus_unconditional.mean().item():+.6f}",
    )

    print(
        "Correct beats Shuffled:",
        f"{(correct_minus_shuffled > 0).float().mean().item():.2%}",
    )

    print(
        "Correct beats Unconditional:",
        f"{(correct_minus_unconditional > 0).float().mean().item():.2%}",
    )

    print(
        "Correct vs Shuffled output cosine:",
        f"{condition_effect.mean().item():.6f}",
    )

    print(
        "Correct vs Unconditional output cosine:",
        f"{unconditional_effect.mean().item():.6f}",
    )

    print("\n=== PER-CHARACTER RESULTS ===")

    for index, char_uid in enumerate(character_ids):
        print(
            f"{char_uid} | "
            f"Correct={correct_scores[index].item():+.4f} | "
            f"Shuffled={shuffled_scores[index].item():+.4f} | "
            f"Unconditional="
            f"{unconditional_scores[index].item():+.4f}"
        )


def main():
    args = parse_args()

    if args.limit is not None and args.limit < 2:
        raise ValueError("--limit must be at least 2.")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")

    if args.cfg_scale < 0:
        raise ValueError("--cfg-scale must be nonnegative.")

    if args.x0_max_norm <= 0:
        raise ValueError("--x0-max-norm must be positive.")

    model, diffusion, checkpoint = load_m2(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    config = checkpoint["config"]

    dataset = DiffusionDataset(
        root=args.root,
        split=args.split,
        encoder=config["data"]["encoder"],
        single_voice_only=config["data"]["single_voice_only"],
        train_image_sampling=False,
    )

    character_ids, images, oracles = collect_character_data(
        dataset=dataset,
        limit=args.limit,
    )

    # Rotate all character images by one position.
    # No character receives its own image.
    shuffled_images = torch.roll(
        images,
        shifts=1,
        dims=0,
    )

    print("\n=== EVALUATION SETTINGS ===")
    print("Checkpoint:", args.checkpoint)
    print("Epoch:", checkpoint["epoch"])
    print("Device:", next(model.parameters()).device)
    print("Split:", args.split)
    print("Characters:", len(character_ids))
    print("CFG scale:", args.cfg_scale)
    print("X0 max norm:", args.x0_max_norm)
    print(
        "Speaker scale:",
        diffusion.speaker_scale.item(),
    )
    print(
        "Speaker mean norm:",
        diffusion.speaker_mean.norm().item(),
    )

    predictions = generate_paired(
        model=model,
        diffusion=diffusion,
        images=images,
        shuffled_images=shuffled_images,
        batch_size=args.batch_size,
        cfg_scale=args.cfg_scale,
        x0_max_norm=args.x0_max_norm,
        seed=args.seed,
    )

    evaluate(
        character_ids=character_ids,
        predictions=predictions,
        oracles=oracles,
        speaker_mean=diffusion.speaker_mean.cpu(),
    )


if __name__ == "__main__":
    main()
