
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from src.methods.data.embedding_dataset import EmbeddingDataset
from src.methods.components.mlp import VoiceMLP
from src.methods.evaluation.embedding_metrics import (
    evaluate_embeddings,
    aggregate_metrics,
)


ROOT = Path(__file__).resolve().parents[1]


def collect_dataset(dataset, device):
    images = []
    voices = []
    character_ids = []
    games = []
    actor_seen = []

    for i in range(len(dataset)):
        sample = dataset[i]

        images.append(sample["image_embedding"])
        voices.append(sample["voice_prototype"])
        character_ids.append(sample["character_id"])
        games.append(sample["game"])
        actor_seen.append(sample["actor_seen"])

    return {
        "images": torch.stack(images).to(device),
        "voices": F.normalize(
            torch.stack(voices).to(device), dim=-1
        ),
        "character_ids": character_ids,
        "games": games,
        "actor_seen": actor_seen,
    }


def print_metrics(label, result):
    if result is None:
        print(f"{label}: no samples")
        return

    print(
        f"{label:20s} | "
        f"N={result['count']:4d} | "
        f"Cos={result['cosine']:.4f} | "
        f"R@1={result['r1']:.4f} | "
        f"R@5={result['r5']:.4f} | "
        f"MRR={result['mrr']:.4f}"
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="outputs/m1_all/best.pt",
    )
    parser.add_argument(
        "--games",
        default="all",
    )
    parser.add_argument(
        "--split",
        default="val",
        choices=["val", "test"],
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint = torch.load(
        ROOT / args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint["config"]

    model = VoiceMLP(
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        output_dim=config["output_dim"],
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    # Evaluation dataset
    eval_dataset = EmbeddingDataset(
        root=ROOT,
        split=args.split,
        games=args.games,
        encoder=config["encoder"],
        train_image_sampling=False,
        single_voice_only=True,
    )

    # Training voices for the mean baseline
    # Use the training population of the selected model
    train_games = config.get(
        "game", config.get("games", "all")
    )

    train_dataset = EmbeddingDataset(
        root=ROOT,
        split="train",
        games=train_games,
        encoder=config["encoder"],
        train_image_sampling=False,
        single_voice_only=True,
    )

    data = collect_dataset(eval_dataset, device)
    train_data = collect_dataset(train_dataset, device)

    predictions = F.normalize(
        model(data["images"]), dim=-1
    )

    # M1 embedding metrics
    metrics = evaluate_embeddings(
        predictions=predictions,
        targets=data["voices"],
        query_ids=data["character_ids"],
    )

    print("\n===== M1 EMBEDDING EVALUATION =====")
    print("Checkpoint:", args.checkpoint)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print("Evaluation split:", args.split)
    print("Gallery size:", len(eval_dataset))

    print_metrics(
        "M1 Overall",
        aggregate_metrics(metrics),
    )

    # Mean voice prototype baseline
    mean_voice = F.normalize(
        train_data["voices"].mean(
            dim=0, keepdim=True
        ),
        dim=-1,
    )

    baseline_predictions = mean_voice.expand_as(
        data["voices"]
    )

    baseline_metrics = evaluate_embeddings(
        predictions=baseline_predictions,
        targets=data["voices"],
        query_ids=data["character_ids"],
    )

    print_metrics(
        "Mean Baseline",
        aggregate_metrics(baseline_metrics),
    )

    # Seen / Unseen actors
    print("\n===== ACTOR SPLIT =====")

    for label in ["seen", "unseen"]:
        indices = [
            i
            for i, value in enumerate(data["actor_seen"])
            if value.strip().lower() == (
                "true" if label == "seen" else "false"
            )
        ]

        index_tensor = torch.tensor(
            indices,
            device=device,
            dtype=torch.long,
        )

        print_metrics(
            label,
            aggregate_metrics(metrics, index_tensor),
        )

    print(
        "Actor labels:",
        sorted(set(data["actor_seen"])),
    )

    # Per-game metrics
    print("\n===== PER-GAME EVALUATION =====")

    for game in sorted(set(data["games"])):
        indices = [
            i
            for i, g in enumerate(data["games"])
            if g == game
        ]

        index_tensor = torch.tensor(
            indices,
            device=device,
            dtype=torch.long,
        )

        print_metrics(
            game,
            aggregate_metrics(metrics, index_tensor),
        )


if __name__ == "__main__":
    main()
