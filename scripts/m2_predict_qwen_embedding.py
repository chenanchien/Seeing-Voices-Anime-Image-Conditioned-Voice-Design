
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.methods.data.embedding_loader import load_character_images
from src.methods.m2.inference import (
    load_m2,
    predict_speaker_embeddings,
    resolve_device,
)


def parse_args():
    """Parse arguments for M2 speaker embedding prediction."""
    parser = argparse.ArgumentParser(
        description="Predict Qwen speaker embeddings from CLIP images."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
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
        default=3,
        help="Maximum number of characters; use 0 for all.",
    )

    parser.add_argument(
        "--char-uid",
        type=str,
        default=None,
        help="Generate embeddings for one specific character.",
    )

    parser.add_argument(
        "--samples-per-character",
        type=int,
        default=1,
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
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--x0-max-norm",
        type=float,
        default=None,
        help="Optional predicted x0 norm clipping threshold in diffusion space.",
    )

    return parser.parse_args()


def load_image_conditions(
    root: Path,
    split: str,
    encoder: str,
    single_voice_only: bool,
    char_uid: str | None,
    limit: int,
) -> tuple[list[str], np.ndarray]:
    """
    Load mean CLIP embeddings for characters in a dataset split.

    This function does not read voice embeddings or reference audio.
    """
    split_path = root / "splits/main.csv"

    if not split_path.is_file():
        raise FileNotFoundError(split_path)

    split_df = pd.read_csv(split_path)

    required_columns = {
        "char_uid",
        "game",
        "split",
        "multi_voice",
    }

    missing_columns = required_columns - set(split_df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing split columns: {sorted(missing_columns)}"
        )

    split_df = split_df[
        split_df["split"] == split
    ].copy()

    if single_voice_only:
        split_df = split_df[
            ~split_df["multi_voice"].fillna(True).astype(bool)
        ]

    if char_uid is not None:
        split_df = split_df[
            split_df["char_uid"] == char_uid
        ]

        if split_df.empty:
            raise ValueError(
                f"Character {char_uid!r} is not eligible "
                f"for split {split!r}."
            )

    split_df = split_df.sort_values(
        ["game", "char_uid"]
    )

    selected_ids = []
    image_vectors = []
    missing_images = []

    for game, game_rows in split_df.groupby(
        "game",
        sort=True,
    ):
        image_mapping, _ = load_character_images(
            root,
            game,
            encoder=encoder,
        )

        for character in game_rows.itertuples(index=False):
            uid = str(character.char_uid)

            if uid not in image_mapping:
                missing_images.append(uid)
                continue

            vectors = np.asarray(
                image_mapping[uid],
                dtype=np.float32,
            )

            if vectors.ndim != 2:
                raise ValueError(
                    f"Expected image embeddings (N, D) for {uid}, "
                    f"got {vectors.shape}."
                )

            if vectors.shape[0] == 0:
                raise ValueError(
                    f"No images available for {uid}."
                )

            if not np.isfinite(vectors).all():
                raise ValueError(
                    f"Non-finite image embedding for {uid}."
                )

            # Match the deterministic mean-image inference setup.
            mean_image = vectors.mean(
                axis=0,
                dtype=np.float32,
            )

            selected_ids.append(uid)
            image_vectors.append(mean_image)

    if missing_images:
        raise ValueError(
            f"{len(missing_images)} characters have no CLIP "
            f"embeddings. Examples: {missing_images[:5]}"
        )

    if not selected_ids:
        raise ValueError("No eligible characters found.")

    if char_uid is None and limit > 0:
        selected_ids = selected_ids[:limit]
        image_vectors = image_vectors[:limit]

    image_array = np.stack(
        image_vectors,
        axis=0,
    ).astype(np.float32)

    return selected_ids, image_array


def main():
    args = parse_args()

    if args.limit < 0:
        raise ValueError("--limit must be >= 0.")

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")

    if args.samples_per_character < 1:
        raise ValueError(
            "--samples-per-character must be >= 1."
        )

    if args.cfg_scale < 0:
        raise ValueError("--cfg-scale must be nonnegative.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = resolve_device(args.device)

    model, diffusion, checkpoint = load_m2(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    config = checkpoint["config"]
    data_config = config["data"]

    character_ids, image_conditions = load_image_conditions(
        root=args.root,
        split=args.split,
        encoder=data_config["encoder"],
        single_voice_only=data_config["single_voice_only"],
        char_uid=args.char_uid,
        limit=args.limit,
    )

    if image_conditions.shape[1] != model.image_dim:
        raise ValueError(
            f"Image dimension mismatch: "
            f"{image_conditions.shape[1]} vs {model.image_dim}."
        )

    output_path = args.output

    if output_path is None:
        output_path = (
            Path("outputs/m2/predictions")
            / f"{args.split}.npz"
        )

    generated_embeddings = []
    output_ids = []
    output_sample_ids = []

    print("\n=== M2 EMBEDDING INFERENCE ===", flush=True)
    print(f"Checkpoint: {args.checkpoint}", flush=True)
    print(f"Checkpoint epoch: {checkpoint['epoch']}", flush=True)
    print(f"Device: {device}", flush=True)
    print(f"Split: {args.split}", flush=True)
    print(f"Characters: {len(character_ids)}", flush=True)
    print(
        f"Samples per character: {args.samples_per_character}",
        flush=True,
    )
    print(f"CFG scale: {args.cfg_scale}", flush=True)
    print(
        f"Reverse steps: {diffusion.num_timesteps}",
        flush=True,
    )
    print(
        f"Speaker scale: {diffusion.speaker_scale.item():.6f}",
        flush=True,
    )

    for start in range(
        0,
        len(character_ids),
        args.batch_size,
    ):
        end = min(
            start + args.batch_size,
            len(character_ids),
        )

        batch_images = torch.from_numpy(
            image_conditions[start:end]
        )

        batch_generated = predict_speaker_embeddings(
            model=model,
            diffusion=diffusion,
            image_embeddings=batch_images,
            cfg_scale=args.cfg_scale,
            x0_max_norm=args.x0_max_norm,
            samples_per_character=args.samples_per_character,
        )

        batch_generated = batch_generated.cpu().numpy().astype(
            np.float32
        )

        if not np.isfinite(batch_generated).all():
            raise RuntimeError(
                f"Non-finite speaker embeddings in batch {start}:{end}."
            )

        for index, uid in enumerate(
            character_ids[start:end]
        ):
            for sample_index in range(args.samples_per_character):
                embedding = batch_generated[
                    index,
                    sample_index,
                ]

                generated_embeddings.append(embedding)
                output_ids.append(uid)
                output_sample_ids.append(sample_index)

                print(
                    f"{uid} | "
                    f"sample={sample_index + 1} | "
                    f"norm={np.linalg.norm(embedding):.4f}",
                    flush=True,
                )

        print(
            f"Processed {end}/{len(character_ids)} characters",
            flush=True,
        )

    if not generated_embeddings:
        raise RuntimeError("No embeddings were generated.")

    all_embeddings = np.stack(
        generated_embeddings,
        axis=0,
    ).astype(np.float32)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        output_path,
        keys=np.asarray(output_ids, dtype=np.str_),
        emb=all_embeddings,
        sample_ids=np.asarray(
            output_sample_ids,
            dtype=np.int32,
        ),
        cfg_scale=np.float32(args.cfg_scale),
        speaker_scale=np.float32(
            diffusion.speaker_scale.item()
        ),
        checkpoint_epoch=np.int32(checkpoint["epoch"]),
    )

    print("\n=== GENERATION COMPLETE ===", flush=True)
    print(f"Output shape: {all_embeddings.shape}")
    print(
        f"Mean embedding norm: "
        f"{np.linalg.norm(all_embeddings, axis=1).mean():.4f}"
    )
    print(f"Saved to: {output_path}", flush=True)


if __name__ == "__main__":
    main()
