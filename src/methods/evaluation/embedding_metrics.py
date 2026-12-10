
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate_embeddings(
    predictions,
    targets,
    query_ids,
    gallery_embeddings=None,
    gallery_ids=None,
):
    """
    Evaluate predicted speaker embeddings against target embeddings.

    Args:
        predictions: Tensor [N, D].
        targets: Tensor [N, D].
        query_ids: List[str] of length N.
        gallery_embeddings: Optional tensor [G, D].
        gallery_ids: Optional List[str] of length G.

    Returns:
        Dictionary of per-query metrics:
            cosine: [N]
            r1: [N]
            r5: [N]
            mrr: [N]
            rank: [N]

    The embedding dimension D is 2048 for Qwen speaker embeddings.
    """

    # Validate prediction and target shapes.
    if predictions.ndim != 2 or targets.ndim != 2:
        raise ValueError(
            "Predictions and targets must have shape [N, D]"
        )

    if predictions.shape != targets.shape:
        raise ValueError(
            "Predictions and targets must have identical shapes"
        )

    if len(query_ids) != predictions.size(0):
        raise ValueError(
            "Number of query IDs must match predictions"
        )

    if predictions.size(0) == 0:
        raise ValueError("Evaluation batch cannot be empty")

    if len(set(query_ids)) != len(query_ids):
        raise ValueError("Duplicate query character IDs")

    # Validate optional gallery arguments.
    if (gallery_embeddings is None) != (gallery_ids is None):
        raise ValueError(
            "gallery_embeddings and gallery_ids "
            "must be provided together"
        )

    if gallery_embeddings is not None:
        if gallery_embeddings.ndim != 2:
            raise ValueError(
                "Gallery embeddings must have shape [G, D]"
            )

        if gallery_embeddings.size(1) != predictions.size(1):
            raise ValueError(
                "Gallery embedding dimension mismatch"
            )

        if len(gallery_ids) != gallery_embeddings.size(0):
            raise ValueError(
                "Number of gallery IDs must match gallery embeddings"
            )

    # Normalize all embeddings for cosine similarity.
    predictions = F.normalize(
        predictions.float(),
        dim=-1,
    )

    targets = F.normalize(
        targets.float(),
        dim=-1,
    )

    # Use target embeddings as the default retrieval gallery.
    if gallery_embeddings is None:
        gallery_embeddings = targets
        gallery_ids = query_ids
    else:
        gallery_embeddings = F.normalize(
            gallery_embeddings.float().to(predictions.device),
            dim=-1,
        )

    # Validate gallery character IDs.
    if len(set(gallery_ids)) != len(gallery_ids):
        raise ValueError(
            "Duplicate gallery character IDs"
        )

    gallery_lookup = {
        char_id: index
        for index, char_id in enumerate(gallery_ids)
    }

    if any(char_id not in gallery_lookup for char_id in query_ids):
        raise ValueError(
            "Some query characters are missing from gallery"
        )

    # Calculate cosine similarity with each correct target.
    cosine_per_query = F.cosine_similarity(
        predictions,
        targets,
        dim=-1,
    )

    # Calculate retrieval similarity against the gallery.
    scores = predictions @ gallery_embeddings.T

    # Identify the correct gallery index for each query.
    correct_indices = torch.tensor(
        [gallery_lookup[char_id] for char_id in query_ids],
        device=scores.device,
        dtype=torch.long,
    )

    # Sort gallery candidates by descending similarity.
    # Tied scores follow the ordering returned by argsort.
    rankings = scores.argsort(
        dim=1,
        descending=True,
    )

    # Find the rank of the correct character for each query.
    ranks = (
        rankings == correct_indices[:, None]
    ).int().argmax(dim=1) + 1

    # Calculate per-query retrieval metrics.
    return {
        "cosine": cosine_per_query,
        "r1": (ranks <= 1).float(),
        "r5": (ranks <= 5).float(),
        "mrr": 1.0 / ranks.float(),
        "rank": ranks,
    }


def aggregate_metrics(metrics, indices=None):
    """
    Aggregate per-query metrics over selected samples.

    Args:
        metrics: Dictionary returned by evaluate_embeddings().
        indices: Optional tensor or list of sample indices.

    Returns:
        Dictionary containing:
            count
            cosine
            r1
            r5
            mrr

        Returns None if no samples are selected.
    """

    if indices is None:
        indices = torch.arange(
            len(metrics["cosine"]),
            device=metrics["cosine"].device,
        )

    if len(indices) == 0:
        return None

    return {
        "count": len(indices),
        "cosine": metrics["cosine"][indices].mean().item(),
        "r1": metrics["r1"][indices].mean().item(),
        "r5": metrics["r5"][indices].mean().item(),
        "mrr": metrics["mrr"][indices].mean().item(),
    }
