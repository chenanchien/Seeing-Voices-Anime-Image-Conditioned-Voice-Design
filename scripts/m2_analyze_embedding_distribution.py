
from pathlib import Path

import numpy as np


PRED_PATH = Path("outputs/m2/predictions/test_pilot.npz")
ORACLE_PATH = Path(
    "data/embeddings/qwen-speaker/speaker_prototypes.npz"
)


def summarize(name, embeddings):
    """Summarize speaker embedding magnitude and diversity."""
    embeddings = embeddings.astype(np.float32)

    norms = np.linalg.norm(embeddings, axis=-1)

    unit = embeddings / np.maximum(
        norms[:, None],
        1e-8,
    )

    cosine = unit @ unit.T

    mask = ~np.eye(len(embeddings), dtype=bool)

    print(f"\n=== {name} ===")
    print("Shape:", embeddings.shape)
    print("Mean norm:", norms.mean())
    print("Median norm:", np.median(norms))
    print("Norm std:", norms.std())
    print("Mean inter-character cosine:", cosine[mask].mean())
    print("Median inter-character cosine:", np.median(cosine[mask]))
    print("Mean per-dimension std:", embeddings.std(axis=0).mean())


def main():
    if not PRED_PATH.exists():
        raise FileNotFoundError(PRED_PATH)

    with np.load(PRED_PATH) as data:
        pred_keys = data["keys"].astype(str)
        pred_emb = data["emb"]

    with np.load(ORACLE_PATH) as data:
        oracle_keys = data["keys"].astype(str)
        oracle_emb = data["emb"]

    lookup = {
        key: index
        for index, key in enumerate(oracle_keys)
    }

    matched = [
        (i, lookup[key])
        for i, key in enumerate(pred_keys)
        if key in lookup
    ]

    if len(matched) < 2:
        raise ValueError("Not enough matched characters.")

    predicted = np.stack([
        pred_emb[i] for i, _ in matched
    ])

    oracle = np.stack([
        oracle_emb[j] for _, j in matched
    ])

    print("Matched characters:", len(matched))

    summarize("M2 Predictions", predicted)
    summarize("Oracle Prototypes", oracle)


if __name__ == "__main__":
    main()
