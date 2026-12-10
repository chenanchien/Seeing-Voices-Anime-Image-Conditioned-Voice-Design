
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src.methods.data.diffusion_dataset import DiffusionDataset
from src.methods.m2.inference import load_m2


def parse_args():
    """Parse reverse diffusion distribution diagnostic arguments."""
    parser = argparse.ArgumentParser(
        description="Compare forward and reverse DDPM distributions."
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
        default=8,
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

    parser.add_argument(
        "--cfg-scale",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--x0-max-norm",
        type=float,
        default=50.0,
        help="Set to 0 to disable predicted-x0 clipping.",
    )

    parser.add_argument(
        "--timesteps",
        type=int,
        nargs="+",
        default=[
            999,
            900,
            700,
            500,
            300,
            100,
            0,
        ],
    )

    return parser.parse_args()


def set_seed(seed):
    """Seed PyTorch random number generators."""
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collect_samples(dataset, limit):
    """Collect one speaker clip and image representation per character."""
    selected_indices = []
    seen_characters = set()

    for index, record in enumerate(dataset.records):
        char_uid = record["char_uid"]

        if char_uid in seen_characters:
            continue

        seen_characters.add(char_uid)
        selected_indices.append(index)

        if len(selected_indices) >= limit:
            break

    if not selected_indices:
        raise RuntimeError(
            "No valid speaker samples were found."
        )

    samples = [
        dataset[index]
        for index in selected_indices
    ]

    images = torch.stack(
        [
            sample["image_embedding"]
            for sample in samples
        ],
        dim=0,
    )

    speakers = torch.stack(
        [
            sample["speaker_embedding"]
            for sample in samples
        ],
        dim=0,
    )

    return images, speakers


def tensor_statistics(values):
    """Compute descriptive statistics for a batch of vectors."""
    values = values.detach().float()

    norms = values.norm(dim=-1)

    return {
        "norm": norms.mean().item(),
        "rms": values.square().mean().sqrt().item(),
        "mean": values.mean().item(),
        "std": values.std(unbiased=False).item(),
        "abs_max": values.abs().max().item(),
    }


def print_distribution_table(records):
    """Display forward and reverse distribution comparisons."""
    print("\n=== FORWARD VS REVERSE DISTRIBUTION ===")

    print(
        f"{'t':>5} "
        f"{'Forward Norm':>14} "
        f"{'Reverse Norm':>14} "
        f"{'Norm Ratio':>12} "
        f"{'Forward RMS':>13} "
        f"{'Reverse RMS':>13}"
    )

    for record in records:
        forward = record["forward"]
        reverse = record["reverse"]

        norm_ratio = (
            reverse["norm"]
            / max(forward["norm"], 1e-8)
        )

        print(
            f"{record['t']:>5} "
            f"{forward['norm']:>14.4f} "
            f"{reverse['norm']:>14.4f} "
            f"{norm_ratio:>12.4f} "
            f"{forward['rms']:>13.4f} "
            f"{reverse['rms']:>13.4f}"
        )

    print("\n=== ADDITIONAL DISTRIBUTION STATISTICS ===")

    print(
        f"{'t':>5} "
        f"{'Fwd Mean':>11} "
        f"{'Rev Mean':>11} "
        f"{'Fwd Std':>11} "
        f"{'Rev Std':>11} "
        f"{'Rev AbsMax':>12}"
    )

    for record in records:
        forward = record["forward"]
        reverse = record["reverse"]

        print(
            f"{record['t']:>5} "
            f"{forward['mean']:>11.5f} "
            f"{reverse['mean']:>11.5f} "
            f"{forward['std']:>11.5f} "
            f"{reverse['std']:>11.5f} "
            f"{reverse['abs_max']:>12.5f}"
        )


def print_noise_table(records):
    """Display denoiser behavior on forward and reverse samples."""
    print("\n=== DENOISER DIAGNOSTICS ===")

    print(
        f"{'t':>5} "
        f"{'Forward MSE':>13} "
        f"{'Zero MSE':>11} "
        f"{'Fwd PredNorm':>14} "
        f"{'Rev PredNorm':>14} "
        f"{'Rev Cond %':>12}"
    )

    for record in records:
        print(
            f"{record['t']:>5} "
            f"{record['forward_mse']:>13.6f} "
            f"{record['zero_mse']:>11.6f} "
            f"{record['forward_pred_norm']:>14.4f} "
            f"{record['reverse_pred_norm']:>14.4f} "
            f"{record['reverse_cond_delta_pct']:>11.4f}%"
        )


@torch.inference_mode()
def evaluate_timestep(
    model,
    diffusion,
    x0,
    images,
    reverse_xt,
    timestep,
):
    """
    Compare the forward marginal and current reverse sample.

    Forward noise MSE is evaluated against known Gaussian noise.
    Reverse noise has no known oracle target.
    """
    batch_size = x0.shape[0]
    device = x0.device

    t = torch.full(
        (batch_size,),
        timestep,
        device=device,
        dtype=torch.long,
    )

    forward_xt, true_noise = diffusion.q_sample(
        x_0=x0,
        timesteps=t,
    )

    forward_prediction = model(
        x_t=forward_xt,
        timesteps=t,
        image_embedding=images,
    )

    reverse_prediction = model(
        x_t=reverse_xt,
        timesteps=t,
        image_embedding=images,
    )

    unconditional_prediction = model(
        x_t=reverse_xt,
        timesteps=t,
        image_embedding=images,
        force_unconditional=True,
    )

    forward_mse = F.mse_loss(
        forward_prediction,
        true_noise,
    ).item()

    zero_mse = true_noise.square().mean().item()

    forward_pred_norm = (
        forward_prediction.norm(dim=-1).mean().item()
    )

    reverse_pred_norm = (
        reverse_prediction.norm(dim=-1).mean().item()
    )

    condition_delta = (
        reverse_prediction - unconditional_prediction
    ).norm(dim=-1).mean()

    relative_condition_delta = (
        condition_delta
        / reverse_prediction.norm(dim=-1)
        .mean()
        .clamp_min(1e-8)
        * 100.0
    ).item()

    return {
        "t": timestep,
        "forward": tensor_statistics(forward_xt),
        "reverse": tensor_statistics(reverse_xt),
        "forward_mse": forward_mse,
        "zero_mse": zero_mse,
        "forward_pred_norm": forward_pred_norm,
        "reverse_pred_norm": reverse_pred_norm,
        "reverse_cond_delta_pct": relative_condition_delta,
    }


@torch.inference_mode()
def diagnose_reverse_process(
    model,
    diffusion,
    images,
    speakers,
    timesteps_to_test,
    cfg_scale,
    x0_max_norm,
):
    """Run reverse DDPM and inspect selected timesteps."""
    device = next(model.parameters()).device

    images = images.to(
        device=device,
        dtype=torch.float32,
    )

    speakers = speakers.to(
        device=device,
        dtype=torch.float32,
    )

    x0 = diffusion.normalize_speaker(speakers)

    batch_size = x0.shape[0]

    reverse_xt = torch.randn_like(x0)

    records = []

    test_timesteps = set(timesteps_to_test)

    model.eval()
    diffusion.eval()

    print("\n=== REVERSE SAMPLING ===")
    print("Samples:", batch_size)
    print("True x0 norm:", x0.norm(dim=-1).mean().item())
    print("Initial Gaussian norm:", reverse_xt.norm(dim=-1).mean().item())
    print("CFG scale:", cfg_scale)
    print("X0 max norm:", x0_max_norm)

    for timestep in reversed(
        range(diffusion.num_timesteps)
    ):
        if timestep in test_timesteps and timestep != 0:
            record = evaluate_timestep(
                model=model,
                diffusion=diffusion,
                x0=x0,
                images=images,
                reverse_xt=reverse_xt,
                timestep=timestep,
            )

            records.append(record)

            print(
                f"Observed t={timestep:04d} | "
                f"Forward Norm={record['forward']['norm']:.4f} | "
                f"Reverse Norm={record['reverse']['norm']:.4f} | "
                f"Forward MSE={record['forward_mse']:.6f}",
                flush=True,
            )

        t = torch.full(
            (batch_size,),
            timestep,
            device=device,
            dtype=torch.long,
        )

        reverse_xt = diffusion.p_sample(
            model=model,
            x_t=reverse_xt,
            timesteps=t,
            image_embedding=images,
            cfg_scale=cfg_scale,
            x0_max_norm=x0_max_norm,
        )

        if not torch.isfinite(reverse_xt).all():
            raise RuntimeError(
                f"Non-finite reverse sample at t={timestep}."
            )

    # After applying the t=0 transition, the state is generated x0.
    if 0 in test_timesteps:
        record = evaluate_timestep(
            model=model,
            diffusion=diffusion,
            x0=x0,
            images=images,
            reverse_xt=reverse_xt,
            timestep=0,
        )

        records.append(record)

    records.sort(
        key=lambda record: record["t"],
        reverse=True,
    )

    return records, reverse_xt, x0


def print_final_summary(
    diffusion,
    generated_x0,
    true_x0,
):
    """Summarize the final generated embedding distribution."""
    generated_raw = diffusion.denormalize_speaker(
        generated_x0
    )

    true_raw = diffusion.denormalize_speaker(
        true_x0
    )

    generated_stats = tensor_statistics(
        generated_x0
    )

    true_stats = tensor_statistics(
        true_x0
    )

    print("\n=== FINAL SAMPLE SUMMARY ===")

    print(
        "True centered norm:",
        f"{true_stats['norm']:.6f}",
    )

    print(
        "Generated centered norm:",
        f"{generated_stats['norm']:.6f}",
    )

    print(
        "True raw norm:",
        f"{true_raw.norm(dim=-1).mean().item():.6f}",
    )

    print(
        "Generated raw norm:",
        f"{generated_raw.norm(dim=-1).mean().item():.6f}",
    )

    print(
        "Generated centered RMS:",
        f"{generated_stats['rms']:.6f}",
    )

    print(
        "Generated centered absolute max:",
        f"{generated_stats['abs_max']:.6f}",
    )

    print(
        "\nThese are unpaired distribution statistics, "
        "not per-character reconstruction scores."
    )


def main():
    args = parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be positive.")

    set_seed(args.seed)

    model, diffusion, checkpoint = load_m2(
        checkpoint_path=args.checkpoint,
        device=args.device,
    )

    invalid_timesteps = [
        t
        for t in args.timesteps
        if t < 0 or t >= diffusion.num_timesteps
    ]

    if invalid_timesteps:
        raise ValueError(
            f"Invalid timesteps: {invalid_timesteps}"
        )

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

    x0_max_norm = (
        None
        if args.x0_max_norm == 0
        else args.x0_max_norm
    )

    print("\n=== M2 REVERSE DISTRIBUTION DIAGNOSIS ===")
    print("Checkpoint:", args.checkpoint)
    print("Epoch:", checkpoint["epoch"])
    print("Split:", args.split)
    print("Device:", next(model.parameters()).device)
    print("Characters:", len(images))
    print("Timesteps:", args.timesteps)
    print(
        "Speaker scale:",
        diffusion.speaker_scale.item(),
    )
    print(
        "Speaker mean norm:",
        diffusion.speaker_mean.norm().item(),
    )

    records, generated_x0, true_x0 = (
        diagnose_reverse_process(
            model=model,
            diffusion=diffusion,
            images=images,
            speakers=speakers,
            timesteps_to_test=args.timesteps,
            cfg_scale=args.cfg_scale,
            x0_max_norm=x0_max_norm,
        )
    )

    print_distribution_table(records)
    print_noise_table(records)

    print_final_summary(
        diffusion=diffusion,
        generated_x0=generated_x0,
        true_x0=true_x0,
    )


if __name__ == "__main__":
    main()
