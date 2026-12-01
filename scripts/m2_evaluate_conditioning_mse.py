
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.inference import load_m2


def parse_args():
    """Parse conditioning MSE evaluation arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate image conditioning using paired noise MSE."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/m2/m2-v4-mean-centered/best.pt"),
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
    )
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--timesteps",
        type=int,
        nargs="+",
        default=[100, 300, 500, 700, 900],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    return parser.parse_args()


def collect_samples(dataset, limit):
    """Select one speaker clip per unique character."""
    samples = []
    actors = []
    seen = set()

    for index, record in enumerate(dataset.records):
        character_id = record["char_uid"]

        if character_id in seen:
            continue

        seen.add(character_id)
        samples.append(dataset[index])
        actors.append(record.get("actor_id"))

        if len(samples) >= limit:
            break

    if len(samples) < 2:
        raise RuntimeError(
            "At least two distinct characters are required."
        )

    images = torch.stack(
        [sample["image_embedding"] for sample in samples]
    ).float()

    speakers = torch.stack(
        [sample["speaker_embedding"] for sample in samples]
    ).float()

    character_ids = [
        sample["character_id"] for sample in samples
    ]

    return images, speakers, character_ids, actors


def make_shuffle_indices(character_ids, actor_ids):
    """
    Find a cyclic shuffle with the fewest same-actor matches.

    When possible, every character receives an image from
    a character voiced by a different actor.
    """
    count = len(character_ids)
    best_indices = None
    best_collisions = count + 1

    for shift in range(1, count):
        indices = [
            (index + shift) % count
            for index in range(count)
        ]

        collisions = 0

        for index, shuffled_index in enumerate(indices):
            actor = actor_ids[index]
            shuffled_actor = actor_ids[shuffled_index]

            if (
                actor is not None
                and shuffled_actor is not None
                and actor == shuffled_actor
            ):
                collisions += 1

        if collisions < best_collisions:
            best_collisions = collisions
            best_indices = indices

        if collisions == 0:
            break

    valid_mask = torch.tensor(
        [
            (
                actor_ids[index] is None
                or actor_ids[shuffled_index] is None
                or actor_ids[index] != actor_ids[shuffled_index]
            )
            for index, shuffled_index in enumerate(best_indices)
        ],
        dtype=torch.bool,
    )

    return best_indices, valid_mask, best_collisions


def per_sample_mse(prediction, target):
    """Compute one mean squared error per sample."""
    return (
        (prediction.float() - target.float())
        .square()
        .flatten(start_dim=1)
        .mean(dim=1)
    )


@torch.inference_mode()
def evaluate(
    model,
    diffusion,
    images,
    speakers,
    shuffled_indices,
    valid_mask,
    timesteps_to_test,
    repeats,
):
    """Compare correct, shuffled, and unconditional noise MSE."""
    device = next(model.parameters()).device

    images = images.to(device=device)
    speakers = speakers.to(device=device)
    valid_mask = valid_mask.to(device=device)

    shuffled_images = images[shuffled_indices]
    x0 = diffusion.normalize_speaker(speakers)

    model.eval()
    diffusion.eval()

    results = []

    for timestep in timesteps_to_test:
        correct_errors = []
        shuffled_errors = []
        unconditional_errors = []

        for _ in range(repeats):
            t = torch.full(
                (x0.shape[0],),
                timestep,
                device=device,
                dtype=torch.long,
            )

            # All three conditions receive exactly the same x_t.
            xt, true_noise = diffusion.q_sample(
                x_0=x0,
                timesteps=t,
            )

            predicted_correct = model(
                x_t=xt,
                timesteps=t,
                image_embedding=images,
            )

            predicted_shuffled = model(
                x_t=xt,
                timesteps=t,
                image_embedding=shuffled_images,
            )

            predicted_unconditional = model(
                x_t=xt,
                timesteps=t,
                image_embedding=images,
                force_unconditional=True,
            )

            correct_errors.append(
                per_sample_mse(
                    predicted_correct,
                    true_noise,
                )
            )
            shuffled_errors.append(
                per_sample_mse(
                    predicted_shuffled,
                    true_noise,
                )
            )
            unconditional_errors.append(
                per_sample_mse(
                    predicted_unconditional,
                    true_noise,
                )
            )

        # Shape: (repeats, characters).
        correct = torch.stack(correct_errors)
        shuffled = torch.stack(shuffled_errors)
        unconditional = torch.stack(unconditional_errors)

        # Exclude ambiguous same-actor image substitutions.
        correct = correct[:, valid_mask]
        shuffled = shuffled[:, valid_mask]
        unconditional = unconditional[:, valid_mask]

        shuffle_delta = shuffled - correct
        unconditional_delta = unconditional - correct

        # Average repetitions for each character first.
        per_character_shuffle_delta = shuffle_delta.mean(dim=0)
        per_character_uncond_delta = unconditional_delta.mean(dim=0)

        result = {
            "t": timestep,
            "correct_mse": correct.mean().item(),
            "shuffled_mse": shuffled.mean().item(),
            "unconditional_mse": unconditional.mean().item(),
            "shuffle_gap": shuffle_delta.mean().item(),
            "unconditional_gap": unconditional_delta.mean().item(),
            "shuffle_win_rate": (
                (per_character_shuffle_delta > 0)
                .float()
                .mean()
                .item()
            ),
            "unconditional_win_rate": (
                (per_character_uncond_delta > 0)
                .float()
                .mean()
                .item()
            ),
        }

        results.append(result)

    return results


def print_results(results):
    """Print MSE comparison and condition sensitivity results."""
    print("\n=== CONDITIONING NOISE MSE ===")
    print(
        f"{'t':>5}"
        f"{'Correct':>13}"
        f"{'Shuffled':>13}"
        f"{'Uncond':>13}"
        f"{'Shuffle Gap':>15}"
        f"{'Uncond Gap':>15}"
    )

    for result in results:
        print(
            f"{result['t']:>5}"
            f"{result['correct_mse']:>13.6f}"
            f"{result['shuffled_mse']:>13.6f}"
            f"{result['unconditional_mse']:>13.6f}"
            f"{result['shuffle_gap']:>+15.6f}"
            f"{result['unconditional_gap']:>+15.6f}"
        )

    print("\n=== PER-CHARACTER CONDITIONING WIN RATE ===")
    print(
        f"{'t':>5}"
        f"{'Correct < Shuffled':>22}"
        f"{'Correct < Uncond':>22}"
    )

    for result in results:
        print(
            f"{result['t']:>5}"
            f"{result['shuffle_win_rate'] * 100:>21.2f}%"
            f"{result['unconditional_win_rate'] * 100:>21.2f}%"
        )

    mean_shuffle_gap = sum(
        result["shuffle_gap"] for result in results
    ) / len(results)

    mean_unconditional_gap = sum(
        result["unconditional_gap"] for result in results
    ) / len(results)

    print("\n=== OVERALL SUMMARY ===")
    print(f"Mean Shuffle Gap: {mean_shuffle_gap:+.6f}")
    print(
        f"Mean Unconditional Gap: "
        f"{mean_unconditional_gap:+.6f}"
    )
    print(
        "\nPositive gaps mean correct image conditioning "
        "achieved lower noise MSE."
    )
    print(
        "Small gaps alone do not establish statistical "
        "significance or speaker identity quality."
    )


def main():
    args = parse_args()

    if args.limit < 2:
        raise ValueError("--limit must be at least 2.")

    if args.repeats < 1:
        raise ValueError("--repeats must be positive.")

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, diffusion, checkpoint = load_m2(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    for timestep in args.timesteps:
        if not 0 <= timestep < diffusion.num_timesteps:
            raise ValueError(
                f"Invalid timestep: {timestep}"
            )

    config = checkpoint["config"]

    dataset = DiffusionDataset(
        root=args.root,
        split=args.split,
        encoder=config["data"]["encoder"],
        single_voice_only=config["data"]["single_voice_only"],
        train_image_sampling=False,
    )

    images, speakers, character_ids, actors = collect_samples(
        dataset=dataset,
        limit=args.limit,
    )

    shuffle_indices, valid_mask, collisions = (
        make_shuffle_indices(character_ids, actors)
    )

    if not valid_mask.any():
        raise RuntimeError(
            "No valid different-actor shuffle pairs."
        )

    print("\n=== M2 CONDITIONING MSE EVALUATION ===")
    print("Checkpoint:", args.checkpoint)
    print("Epoch:", checkpoint.get("epoch", "unknown"))
    print("Device:", next(model.parameters()).device)
    print("Split:", args.split)
    print("Characters selected:", len(character_ids))
    print("Valid shuffle pairs:", int(valid_mask.sum()))
    print("Same-actor collisions excluded:", collisions)
    print("Repetitions:", args.repeats)
    print("Timesteps:", args.timesteps)
    print("CFG: Not applied; direct model predictions")
    print("Clipping: Not needed for forward-noised samples")

    results = evaluate(
        model=model,
        diffusion=diffusion,
        images=images,
        speakers=speakers,
        shuffled_indices=shuffle_indices,
        valid_mask=valid_mask,
        timesteps_to_test=args.timesteps,
        repeats=args.repeats,
    )

    print_results(results)


if __name__ == "__main__":
    main()
