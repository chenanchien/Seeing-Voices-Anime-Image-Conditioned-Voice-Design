
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.inference import load_m2


def parse_args():
    """Parse output scaling diagnostic arguments."""
    parser = argparse.ArgumentParser(
        description="Diagnose M2 denoiser output scaling."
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
        default=Path(".",
        ),
    )

    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--timestep",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--multipliers",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 10.0, 100.0],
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
    """Collect one image and speaker embedding per character."""
    indices = []
    seen = set()

    for index, record in enumerate(dataset.records):
        char_uid = record["char_uid"]

        if char_uid in seen:
            continue

        seen.add(char_uid)
        indices.append(index)

        if len(indices) >= limit:
            break

    if not indices:
        raise RuntimeError("No valid samples found.")

    samples = [dataset[index] for index in indices]

    images = torch.stack(
        [sample["image_embedding"] for sample in samples]
    )

    speakers = torch.stack(
        [sample["speaker_embedding"] for sample in samples]
    )

    return images, speakers


@torch.inference_mode()
def diagnose_scaling(
    model,
    diffusion,
    images,
    speakers,
    timestep,
    multipliers,
):
    """Measure the denoiser's response to scaled input vectors."""
    device = next(model.parameters()).device

    images = images.to(device=device, dtype=torch.float32)
    speakers = speakers.to(device=device, dtype=torch.float32)

    x0 = diffusion.normalize_speaker(speakers)

    timesteps = torch.full(
        (len(speakers),),
        timestep,
        dtype=torch.long,
        device=device,
    )

    # Use a real forward-diffused sample as the reference input.
    base_xt, _ = diffusion.q_sample(
        x_0=x0,
        timesteps=timesteps,
    )

    # Capture vectors immediately before and after output LayerNorm.
    activations = {}

    def capture_layernorm(module, inputs, output):
        """Capture LayerNorm inputs and outputs."""
        activations["pre_ln"] = inputs[0].detach()
        activations["post_ln"] = output.detach()

    hook = model.output_head[0].register_forward_hook(
        capture_layernorm
    )

    results = []

    model.eval()

    try:
        for multiplier in multipliers:
            scaled_xt = base_xt * multiplier

            predicted_noise = model(
                x_t=scaled_xt,
                timesteps=timesteps,
                image_embedding=images,
            )

            pre_ln = activations["pre_ln"]
            post_ln = activations["post_ln"]

            input_norm = (
                scaled_xt.norm(dim=-1).mean().item()
            )

            pre_ln_norm = (
                pre_ln.norm(dim=-1).mean().item()
            )

            post_ln_norm = (
                post_ln.norm(dim=-1).mean().item()
            )

            noise_norm = (
                predicted_noise.norm(dim=-1).mean().item()
            )

            input_direction = F.normalize(
                scaled_xt,
                dim=-1,
            )

            radial_projection = (
                (predicted_noise * input_direction)
                .sum(dim=-1)
                .mean()
                .item()
            )

            directional_cosine = (
                F.cosine_similarity(
                    predicted_noise,
                    scaled_xt,
                    dim=-1,
                )
                .mean()
                .item()
            )

            results.append({
                "multiplier": multiplier,
                "input_norm": input_norm,
                "pre_ln_norm": pre_ln_norm,
                "post_ln_norm": post_ln_norm,
                "noise_norm": noise_norm,
                "radial_projection": radial_projection,
                "directional_cosine": directional_cosine,
            })

    finally:
        hook.remove()

    print("\n=== OUTPUT SCALING DIAGNOSIS ===")

    print(
        f"{'Scale':>8}"
        f"{'Input Norm':>14}"
        f"{'Pre-LN Norm':>15}"
        f"{'Post-LN Norm':>16}"
        f"{'Noise Norm':>15}"
    )

    for result in results:
        print(
            f"{result['multiplier']:>8.1f}"
            f"{result['input_norm']:>14.4f}"
            f"{result['pre_ln_norm']:>15.4f}"
            f"{result['post_ln_norm']:>16.4f}"
            f"{result['noise_norm']:>15.4f}"
        )

    print("\n=== NOISE DIRECTION DIAGNOSIS ===")

    print(
        f"{'Scale':>8}"
        f"{'Radial Pred':>16}"
        f"{'Pred/Input Cos':>18}"
        f"{'Noise/Input':>16}"
    )

    for result in results:
        ratio = (
            result["noise_norm"]
            / max(result["input_norm"], 1e-8)
        )

        print(
            f"{result['multiplier']:>8.1f}"
            f"{result['radial_projection']:>16.5f}"
            f"{result['directional_cosine']:>18.5f}"
            f"{ratio:>16.6f}"
        )

    baseline = results[0]

    print("\n=== RELATIVE SCALING ===")

    print(
        f"{'Scale':>8}"
        f"{'Input Growth':>16}"
        f"{'Output Growth':>17}"
    )

    for result in results:
        input_growth = (
            result["input_norm"]
            / max(baseline["input_norm"], 1e-8)
        )

        output_growth = (
            result["noise_norm"]
            / max(baseline["noise_norm"], 1e-8)
        )

        print(
            f"{result['multiplier']:>8.1f}"
            f"{input_growth:>16.4f}"
            f"{output_growth:>17.4f}"
        )


def main():
    args = parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be positive.")

    if any(value <= 0 for value in args.multipliers):
        raise ValueError("All multipliers must be positive.")

    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, diffusion, checkpoint = load_m2(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    if not 0 <= args.timestep < diffusion.num_timesteps:
        raise ValueError("Invalid timestep.")

    config = checkpoint["config"]

    dataset = DiffusionDataset(
        root=args.root,
        split=args.split,
        encoder=config["data"]["encoder"],
        single_voice_only=config["data"]["single_voice_only"],
        train_image_sampling=False,
    )

    images, speakers = collect_samples(
        dataset=dataset,
        limit=args.limit,
    )

    print("\n=== M2 OUTPUT SCALING TEST ===")
    print("Checkpoint:", args.checkpoint)
    print("Epoch:", checkpoint["epoch"])
    print("Device:", next(model.parameters()).device)
    print("Characters:", len(images))
    print("Timestep:", args.timestep)
    print("Input multipliers:", args.multipliers)

    diagnose_scaling(
        model=model,
        diffusion=diffusion,
        images=images,
        speakers=speakers,
        timestep=args.timestep,
        multipliers=args.multipliers,
    )


if __name__ == "__main__":
    main()
