
import numpy as np

from src.methods.data.diffusion_dataset import DiffusionDataset

def main():
    dataset = DiffusionDataset(
        root=".",
        split="train",
        encoder="clip-l14",
        train_image_sampling=False,
        single_voice_only=True,
    )

    embeddings = np.stack(
        [
            dataset.voice_embeddings[record["game"]][
                record["embedding_index"]
            ]
            for record in dataset.records
        ],
        axis=0,
    ).astype(np.float32)

    mean_vector = embeddings.mean(axis=0)
    centered = embeddings - mean_vector

    original_norms = np.linalg.norm(embeddings, axis=1)
    centered_norms = np.linalg.norm(centered, axis=1)

    # RMS value per centered embedding dimension.
    centered_scale = float(
        np.sqrt(np.mean(centered.astype(np.float64) ** 2))
    )

    print("\n=== M2 TRAIN CLIP EMBEDDINGS ===")
    print("Training clips:", len(embeddings))
    print("Mean embedding norm:", original_norms.mean())
    print("Mean vector norm:", np.linalg.norm(mean_vector))
    print("Mean centered norm:", centered_norms.mean())
    print("Centered norm std:", centered_norms.std())

    print("\n=== CENTERING RATIOS ===")
    print(
        "Mean vector / embedding norm:",
        np.linalg.norm(mean_vector) / original_norms.mean(),
    )
    print(
        "Centered / original norm:",
        centered_norms.mean() / original_norms.mean(),
    )

    print("\n=== PROPOSED DIFFUSION SCALE ===")
    print("Centered speaker scale:", centered_scale)
    print(
        "Mean normalized centered norm:",
        centered_norms.mean() / centered_scale,
    )


if __name__ == "__main__":
    main()
