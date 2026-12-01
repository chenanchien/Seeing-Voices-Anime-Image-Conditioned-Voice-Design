
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.inference import load_m2


def parse_args():
    """Parse oracle DDPM sampling test arguments."""
    parser = argparse.ArgumentParser(
        description="Test DDPM reverse sampling with an oracle denoiser."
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
        default=4,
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


class OracleDenoiser(nn.Module):
    """
    Predict exact Gaussian noise given the ground-truth x0.

    This oracle is only for verifying reverse diffusion mathematics.
    It is not a usable generative model.
    """

    def __init__(
        self,
        diffusion,
        target_x0: torch.Tensor,
    ):
        super().__init__()

        self.diffusion = diffusion
        self.register_buffer(
            "target_x0",
            target_x0.detach().clone(),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        image_embedding: torch.Tensor,
        cond_drop_mask=None,
        force_unconditional: bool = False,
    ) -> torch.Tensor:
        """Return exact epsilon for the current x_t and true x0."""
        sqrt_alpha_bar = self.diffusion._extract(
            self.diffusion.sqrt_alphas_cumprod,
            timesteps,
            x_t,
        )

        sqrt_one_minus_alpha_bar = self.diffusion._extract(
            self.diffusion.sqrt_one_minus_alphas_cumprod,
            timesteps,
            x_t,
        )

        return (
            x_t - sqrt_alpha_bar * self.target_x0
        ) / sqrt_one_minus_alpha_bar.clamp_min(1e-12)


def collect_samples(dataset, limit):
    """Select one clip from each of several distinct characters."""
    seen_characters = set()
    selected_indices = []

    for index, record in enumerate(dataset.records):
        character_id = record["char_uid"]

        if character_id in seen_characters:
            continue

        seen_characters.add(character_id)
        selected_indices.append(index)

        if len(selected_indices) >= limit:
            break

    if not selected_indices:
        raise RuntimeError(
            "No usable speaker embeddings were found."
        )

    samples = [
        dataset[index]
        for index in selected_indices
    ]

    character_ids = [
        sample["character_id"]
        for sample in samples
    ]

    speaker_embeddings = torch.stack(
        [
            sample["speaker_embedding"]
            for sample in samples
        ],
        dim=0,
    )

    image_embeddings = torch.stack(
        [
            sample["image_embedding"]
            for sample in samples
        ],
        dim=0,
    )

    return (
        character_ids,
        image_embeddings,
        speaker_embeddings,
    )


@torch.inference_mode()
def run_oracle_sampling(
    diffusion,
    oracle,
    initial_xt,
    images,
    target_x0,
    label,
):
    """Run the existing DDPM p_sample for every reverse timestep."""
    device = initial_xt.device
    batch_size = initial_xt.shape[0]

    x_t = initial_xt.clone()

    print(f"\n=== {label} ===")

    for timestep in reversed(
        range(diffusion.num_timesteps)
    ):
        t = torch.full(
            (batch_size,),
            timestep,
            dtype=torch.long,
            device=device,
        )

        x_t = diffusion.p_sample(
            model=oracle,
            x_t=x_t,
            timesteps=t,
            image_embedding=images,
            cfg_scale=1.0,
            x0_max_norm=None,
        )

        if (
            timestep % 100 == 0
            or timestep == diffusion.num_timesteps - 1
        ):
            mean_norm = x_t.norm(
                dim=-1
            ).mean().item()

            mean_distance = (
                (x_t - target_x0)
                .norm(dim=-1)
                .mean()
                .item()
            )

            print(
                f"t={timestep:04d} | "
                f"x_norm={mean_norm:.6f} | "
                f"distance_to_x0={mean_distance:.6f}",
                flush=True,
            )

    return x_t


@torch.inference_mode()
def evaluate_reconstruction(
    diffusion,
    target_x0,
    reconstructed_x0,
    character_ids,
    label,
):
    """Measure oracle reconstruction error in both spaces."""
    target_raw = diffusion.denormalize_speaker(
        target_x0
    )

    reconstructed_raw = diffusion.denormalize_speaker(
        reconstructed_x0
    )

    diffusion_error = (
        reconstructed_x0 - target_x0
    )

    raw_error = reconstructed_raw - target_raw

    diffusion_mse = (
        diffusion_error.square().mean().item()
    )

    raw_mse = raw_error.square().mean().item()

    diffusion_max_error = (
        diffusion_error.abs().max().item()
    )

    raw_max_error = (
        raw_error.abs().max().item()
    )

    centered_cosine = F.cosine_similarity(
        reconstructed_x0,
        target_x0,
        dim=-1,
    )

    raw_cosine = F.cosine_similarity(
        reconstructed_raw,
        target_raw,
        dim=-1,
    )

    print(f"\n=== {label}: RECONSTRUCTION ===")
    print(
        "Diffusion-space MSE:",
        f"{diffusion_mse:.10f}",
    )
    print(
        "Diffusion-space max absolute error:",
        f"{diffusion_max_error:.10f}",
    )
    print(
        "Raw-space MSE:",
        f"{raw_mse:.10f}",
    )
    print(
        "Raw-space max absolute error:",
        f"{raw_max_error:.10f}",
    )
    print(
        "Mean centered cosine:",
        f"{centered_cosine.mean().item():.8f}",
    )
    print(
        "Mean raw cosine:",
        f"{raw_cosine.mean().item():.8f}",
    )

    print("\nPer-character reconstruction:")

    for i, character_id in enumerate(character_ids):
        print(
            f"{character_id} | "
            f"centered_cosine="
            f"{centered_cosine[i].item():.8f} | "
            f"raw_cosine="
            f"{raw_cosine[i].item():.8f}"
        )

    passed = (
        diffusion_max_error < 1e-3
        and centered_cosine.min().item() > 0.9999
    )

    print(
        "\nOracle reconstruction:",
        "PASS" if passed else "FAIL",
    )

    return passed


def main():
    args = parse_args()

    if args.limit < 1:
        raise ValueError(
            "--limit must be at least 1."
        )

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, diffusion, checkpoint = load_m2(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    device = next(model.parameters()).device

    config = checkpoint["config"]

    dataset = DiffusionDataset(
        root=args.root,
        split=args.split,
        encoder=config["data"]["encoder"],
        train_image_sampling=False,
        single_voice_only=config["data"]["single_voice_only"],
    )

    character_ids, images, speakers = collect_samples(
        dataset=dataset,
        limit=args.limit,
    )

    images = images.to(
        device=device,
        dtype=torch.float32,
    )

    speakers = speakers.to(
        device=device,
        dtype=torch.float32,
    )

    target_x0 = diffusion.normalize_speaker(
        speakers
    )

    oracle = OracleDenoiser(
        diffusion=diffusion,
        target_x0=target_x0,
    ).to(device)

    oracle.eval()
    diffusion.eval()

    print("\n=== ORACLE DDPM TEST SETTINGS ===")
    print("Checkpoint:", args.checkpoint)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Device:", device)
    print("Characters:", len(character_ids))
    print("Timesteps:", diffusion.num_timesteps)
    print(
        "Speaker scale:",
        diffusion.speaker_scale.item(),
    )
    print(
        "Speaker mean norm:",
        diffusion.speaker_mean.norm().item(),
    )
    print(
        "Mean target x0 norm:",
        target_x0.norm(dim=-1).mean().item(),
    )
    print("X0 clipping: Disabled")

    # Test A: Start from a true sample of q(x_T | x0).
    final_t = torch.full(
        (len(character_ids),),
        diffusion.num_timesteps - 1,
        dtype=torch.long,
        device=device,
    )

    forward_xt, _ = diffusion.q_sample(
        x_0=target_x0,
        timesteps=final_t,
    )

    reconstructed_forward = run_oracle_sampling(
        diffusion=diffusion,
        oracle=oracle,
        initial_xt=forward_xt,
        images=images,
        target_x0=target_x0,
        label="TEST A: FORWARD-DIFFUSED INITIALIZATION",
    )

    passed_forward = evaluate_reconstruction(
        diffusion=diffusion,
        target_x0=target_x0,
        reconstructed_x0=reconstructed_forward,
        character_ids=character_ids,
        label="TEST A",
    )

    # Test B: Start from standard Gaussian noise.
    gaussian_xt = torch.randn_like(
        target_x0
    )

    reconstructed_gaussian = run_oracle_sampling(
        diffusion=diffusion,
        oracle=oracle,
        initial_xt=gaussian_xt,
        images=images,
        target_x0=target_x0,
        label="TEST B: STANDARD GAUSSIAN INITIALIZATION",
    )

    passed_gaussian = evaluate_reconstruction(
        diffusion=diffusion,
        target_x0=target_x0,
        reconstructed_x0=reconstructed_gaussian,
        character_ids=character_ids,
        label="TEST B",
    )

    print("\n=== FINAL SUMMARY ===")
    print(
        "Test A:",
        "PASS" if passed_forward else "FAIL",
    )
    print(
        "Test B:",
        "PASS" if passed_gaussian else "FAIL",
    )

    if not (
        passed_forward and passed_gaussian
    ):
        raise RuntimeError(
            "Oracle DDPM sampling did not meet "
            "the reconstruction tolerance."
        )

    print(
        "\nDDPM reverse sampling passed "
        "the oracle consistency tests."
    )


if __name__ == "__main__":
    main()
