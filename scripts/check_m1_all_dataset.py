from pathlib import Path

from src.methods.data.embedding_dataset import EmbeddingDataset

ROOT = Path(__file__).resolve().parents[1]


def main():
    for split in ["train", "val", "test"]:
        dataset = EmbeddingDataset(
            root=ROOT,
            split=split,
            games="all",
            encoder="clip-l14",
            single_voice_only=True,
        )

        print(f"\n{split}: {len(dataset)} characters")

        if len(dataset):
            sample = dataset[0]
            print("Image:", sample["image_embedding"].shape)
            print("Voice:", sample["voice_prototype"].shape)
            print("Actor:", sample["actor_id"])
            print("Game:", sample["game"])


if __name__ == "__main__":
    main()