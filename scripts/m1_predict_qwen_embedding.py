
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.methods.data.embedding_dataset import EmbeddingDataset
from src.methods.m1.inference import load_m1


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch predict Qwen speaker embeddings using M1."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/m1/best.pt"),
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test", "all"],
        default="all",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/m1/predictions"),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )
    parser.add_argument(
        "--device",
        default="auto",
    )

    return parser.parse_args()


def resolve_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


@torch.inference_mode()
def predict_split(
    model,
    root,
    split,
    batch_size,
    device,
    output_dir,
):
    """Predict one Qwen speaker embedding per valid character."""
    dataset = EmbeddingDataset(
        root=root,
        split=split,
        encoder="clip-l14",
        train_image_sampling=False,
        single_voice_only=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    all_keys = []
    all_embeddings = []
    all_actor_ids = []
    all_games = []
    all_actor_seen = []

    for batch in loader:
        image_embeddings = batch["image_embedding"].to(device)

        predicted = model(image_embeddings)

        if predicted.ndim != 2 or predicted.shape[1] != 2048:
            raise ValueError(
                f"Unexpected M1 output shape: {tuple(predicted.shape)}"
            )

        if not torch.isfinite(predicted).all():
            raise ValueError("M1 predictions contain non-finite values.")

        all_embeddings.append(
            predicted.float().cpu().numpy()
        )

        all_keys.extend(batch["character_id"])
        all_actor_ids.extend(batch["actor_id"])
        all_games.extend(batch["game"])
        all_actor_seen.extend(batch["actor_seen"])

    if not all_embeddings:
        raise ValueError(f"No valid characters found for split: {split}")

    embeddings = np.concatenate(all_embeddings, axis=0)

    if embeddings.shape != (len(dataset), 2048):
        raise ValueError(
            f"Unexpected prediction shape: {embeddings.shape}"
        )

    if len(set(all_keys)) != len(all_keys):
        raise ValueError("Duplicate character IDs in predictions.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{split}.npz"

    np.savez_compressed(
        output_path,
        keys=np.asarray(all_keys, dtype=str),
        emb=embeddings,
        actor_ids=np.asarray(all_actor_ids, dtype=str),
        games=np.asarray(all_games, dtype=str),
        actor_seen=np.asarray(all_actor_seen, dtype=str),
    )

    norms = np.linalg.norm(embeddings, axis=1)

    print(f"\n=== M1 PREDICTION: {split.upper()} ===")
    print("Characters:", len(all_keys))
    print("Embedding shape:", embeddings.shape)
    print("Mean norm:", float(norms.mean()))
    print("Min norm:", float(norms.min()))
    print("Max norm:", float(norms.max()))
    print("Saved to:", output_path)

    return output_path


def main():
    args = parse_args()

    device = resolve_device(args.device)
    print("Device:", device)

    model = load_m1(
        checkpoint_path=args.checkpoint,
        device=device,
    )

    splits = (
        ["train", "val", "test"]
        if args.split == "all"
        else [args.split]
    )

    for split in splits:
        predict_split(
            model=model,
            root=args.root,
            split=split,
            batch_size=args.batch_size,
            device=device,
            output_dir=args.output_dir,
        )

    print("\nAll requested predictions completed.")


if __name__ == "__main__":
    main()
