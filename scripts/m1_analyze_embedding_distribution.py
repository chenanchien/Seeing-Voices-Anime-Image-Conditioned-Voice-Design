
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args():
    """Parse arguments for M1 speaker embedding analysis."""
    parser = argparse.ArgumentParser(
        description="Compare predicted and real Qwen speaker embeddings."
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("outputs/m1/predictions/test.npz"),
    )
    parser.add_argument(
        "--prototypes",
        type=Path,
        default=Path(
            "data/embeddings/qwen-speaker/speaker_prototypes.npz"
        ),
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=Path("splits/main.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/m1/analysis/test"),
    )

    return parser.parse_args()


def load_embeddings(path):
    """Load a character-level embedding archive."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        if "keys" not in data.files or "emb" not in data.files:
            raise ValueError(
                f"{path} must contain 'keys' and 'emb'."
            )

        keys = np.asarray(data["keys"]).astype(str)
        embeddings = np.asarray(
            data["emb"],
            dtype=np.float32,
        )

    if keys.ndim != 1:
        raise ValueError(f"Invalid keys shape: {keys.shape}")

    if embeddings.shape != (len(keys), 2048):
        raise ValueError(
            f"Invalid embedding shape in {path}: "
            f"{embeddings.shape}"
        )

    if len(set(keys.tolist())) != len(keys):
        raise ValueError(f"Duplicate character IDs in {path}")

    if not np.isfinite(embeddings).all():
        raise ValueError(f"Non-finite embeddings in {path}")

    norms = np.linalg.norm(embeddings, axis=1)

    if np.any(norms <= 0):
        raise ValueError(f"Zero-norm embeddings in {path}")

    return keys, embeddings


def load_split_ids(path, split):
    """Load character IDs belonging to a specified split."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    return {
        row["char_uid"]
        for row in rows
        if row["split"] == split
    }


def normalize_rows(vectors):
    """Normalize rows for cosine calculations only."""
    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    return vectors / np.maximum(norms, 1e-12)


def summarize(values):
    """Compute descriptive statistics for a numeric array."""
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        raise ValueError("Cannot summarize an empty array.")

    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p05": float(np.percentile(values, 5)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def calculate_retrieval(predictions, references):
    """
    Retrieve the correct character among matched Oracle prototypes.

    Both arrays must have matching character order.
    """
    pred_normalized = normalize_rows(predictions)
    ref_normalized = normalize_rows(references)

    similarity = pred_normalized @ ref_normalized.T

    target_indices = np.arange(len(predictions))
    target_cosine = similarity[
        target_indices,
        target_indices,
    ]

    ranking = np.argsort(
        -similarity,
        axis=1,
    )

    ranks = np.array(
        [
            np.flatnonzero(ranking[i] == i)[0] + 1
            for i in range(len(predictions))
        ],
        dtype=np.int32,
    )

    nearest_indices = ranking[:, 0]
    nearest_cosine = similarity[
        target_indices,
        nearest_indices,
    ]

    return {
        "target_cosine": target_cosine,
        "nearest_indices": nearest_indices,
        "nearest_cosine": nearest_cosine,
        "ranks": ranks,
        "top1": float(np.mean(ranks <= 1)),
        "top5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
    }


def analyze_dimensions(predictions, references):
    """Compare per-dimension statistics between embedding sets."""
    pred_mean = predictions.mean(
        axis=0,
        dtype=np.float64,
    )
    ref_mean = references.mean(
        axis=0,
        dtype=np.float64,
    )

    pred_std = predictions.std(
        axis=0,
        dtype=np.float64,
    )
    ref_std = references.std(
        axis=0,
        dtype=np.float64,
    )

    mean_shift = np.abs(pred_mean - ref_mean)

    std_ratio = pred_std / np.maximum(
        ref_std,
        1e-8,
    )

    return {
        "mean_abs_dimension_shift": float(
            np.mean(mean_shift)
        ),
        "pred_mean_dimension_std": float(
            np.mean(pred_std)
        ),
        "oracle_mean_dimension_std": float(
            np.mean(ref_std)
        ),
        "median_dimension_std_ratio": float(
            np.median(std_ratio)
        ),
        "fraction_collapsed_dimensions": float(
            np.mean(
                (ref_std > 1e-4)
                & (pred_std < ref_std * 0.1)
            )
        ),
    }


def save_character_csv(path, rows):
    """Save per-character diagnostic results."""
    fieldnames = [
        "char_uid",
        "pred_norm",
        "oracle_norm",
        "norm_ratio",
        "target_cosine",
        "nearest_oracle_uid",
        "nearest_oracle_cosine",
        "retrieval_rank",
    ]

    with path.open(
        "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()

    pred_keys, pred_emb = load_embeddings(
        args.predictions
    )
    oracle_keys, oracle_emb = load_embeddings(
        args.prototypes
    )

    split_ids = load_split_ids(
        args.split_file,
        args.split,
    )

    pred_lookup = {
        key: index
        for index, key in enumerate(pred_keys)
    }
    oracle_lookup = {
        key: index
        for index, key in enumerate(oracle_keys)
    }

    # Restrict the evaluation to the requested split.
    eligible = [
        uid
        for uid in pred_keys
        if uid in split_ids
    ]

    missing_oracle = [
        uid
        for uid in eligible
        if uid not in oracle_lookup
    ]

    if missing_oracle:
        raise ValueError(
            f"{len(missing_oracle)} prediction characters "
            f"have no Oracle prototypes. "
            f"Examples: {missing_oracle[:5]}"
        )

    if not eligible:
        raise ValueError(
            f"No predictions matched split {args.split!r}."
        )

    predictions = np.stack(
        [
            pred_emb[pred_lookup[uid]]
            for uid in eligible
        ]
    )

    references = np.stack(
        [
            oracle_emb[oracle_lookup[uid]]
            for uid in eligible
        ]
    )

    pred_norms = np.linalg.norm(
        predictions,
        axis=1,
    )
    oracle_norms = np.linalg.norm(
        references,
        axis=1,
    )

    norm_ratios = pred_norms / oracle_norms

    retrieval = calculate_retrieval(
        predictions,
        references,
    )

    dimension_metrics = analyze_dimensions(
        predictions,
        references,
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    for index, uid in enumerate(eligible):
        nearest_index = int(
            retrieval["nearest_indices"][index]
        )

        rows.append({
            "char_uid": uid,
            "pred_norm": float(pred_norms[index]),
            "oracle_norm": float(oracle_norms[index]),
            "norm_ratio": float(norm_ratios[index]),
            "target_cosine": float(
                retrieval["target_cosine"][index]
            ),
            "nearest_oracle_uid": eligible[nearest_index],
            "nearest_oracle_cosine": float(
                retrieval["nearest_cosine"][index]
            ),
            "retrieval_rank": int(
                retrieval["ranks"][index]
            ),
        })

    save_character_csv(
        args.output_dir / "per_character.csv",
        rows,
    )

    summary = {
        "split": args.split,
        "num_characters": len(eligible),
        "prediction_file": str(args.predictions),
        "oracle_file": str(args.prototypes),
        "prediction_norm": summarize(pred_norms),
        "oracle_norm": summarize(oracle_norms),
        "norm_ratio": summarize(norm_ratios),
        "target_cosine": summarize(
            retrieval["target_cosine"]
        ),
        "nearest_oracle_cosine": summarize(
            retrieval["nearest_cosine"]
        ),
        "retrieval": {
            "top1": retrieval["top1"],
            "top5": retrieval["top5"],
            "mrr": retrieval["mrr"],
            "candidate_count": len(eligible),
        },
        "dimensions": dimension_metrics,
    }

    with (
        args.output_dir / "summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n=== M1 EMBEDDING DISTRIBUTION ANALYSIS ===")
    print(f"Split: {args.split}")
    print(f"Characters: {len(eligible)}")
    print()

    print("[EMBEDDING NORM]")
    print(
        f"M1:     mean={pred_norms.mean():.4f}, "
        f"median={np.median(pred_norms):.4f}"
    )
    print(
        f"Oracle: mean={oracle_norms.mean():.4f}, "
        f"median={np.median(oracle_norms):.4f}"
    )
    print(
        f"Norm ratio: mean={norm_ratios.mean():.4f}, "
        f"median={np.median(norm_ratios):.4f}"
    )
    print()

    print("[SPEAKER SIMILARITY]")
    print(
        f"Target cosine: "
        f"{retrieval['target_cosine'].mean():.4f}"
    )
    print(
        f"Nearest Oracle cosine: "
        f"{retrieval['nearest_cosine'].mean():.4f}"
    )
    print()

    print("[RETRIEVAL WITHIN MATCHED SPLIT]")
    print(f"Top-1: {retrieval['top1']:.2%}")
    print(f"Top-5: {retrieval['top5']:.2%}")
    print(f"MRR:   {retrieval['mrr']:.4f}")
    print()

    print("[PER-DIMENSION DISTRIBUTION]")
    for key, value in dimension_metrics.items():
        print(f"{key}: {value:.6f}")

    print()
    print(f"Saved: {args.output_dir / 'summary.json'}")
    print(f"Saved: {args.output_dir / 'per_character.csv'}")


if __name__ == "__main__":
    main()
