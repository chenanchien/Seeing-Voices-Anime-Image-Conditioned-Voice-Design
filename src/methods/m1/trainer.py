
"""Training and validation utilities for M1 V2."""

import torch
import torch.nn.functional as F

from src.methods.evaluation.embedding_metrics import (
    evaluate_embeddings,
    aggregate_metrics,
)


def compute_m1_loss(
    predictions,
    targets,
    actor_ids,
    info_criterion,
    cosine_criterion,
    lambda_cosine=1.0,
    lambda_mse=1.0,
):
    """Compute actor-aware contrastive, cosine, and regression losses."""

    # Actor-aware contrastive loss.
    loss_info = info_criterion(
        predictions,
        targets,
        actor_ids,
    )

    # Cosine regression loss.
    loss_cosine = cosine_criterion(
        predictions,
        targets,
    )

    # Magnitude-aware regression loss.
    # Normalize the loss scale, not the embedding vectors.
    target_mean_square = (
        targets.detach()
        .float()
        .square()
        .mean()
        .clamp_min(1e-8)
    )

    loss_mse = F.mse_loss(
        predictions.float(),
        targets.float(),
    ) / target_mean_square

    # Combined training objective.
    total_loss = (
        loss_info
        + lambda_cosine * loss_cosine
        + lambda_mse * loss_mse
    )

    return total_loss, loss_info, loss_cosine, loss_mse


def compute_norm_metrics(predictions, targets):
    """Measure predicted and target speaker embedding magnitudes."""

    pred_norms = predictions.float().norm(dim=-1)
    target_norms = targets.float().norm(dim=-1)

    return {
        "pred_norm": pred_norms.mean().item(),
        "target_norm": target_norms.mean().item(),
        "norm_ratio": (
            pred_norms / target_norms.clamp_min(1e-8)
        ).mean().item(),
    }


def train_one_epoch(
    model,
    loader,
    optimizer,
    info_criterion,
    cosine_criterion,
    device,
    lambda_cosine=1.0,
    max_grad_norm=1.0,
    lambda_mse=1.0,
):
    """Train the M1 mapper for one epoch."""

    model.train()

    totals = {
        "loss": 0.0,
        "infonce": 0.0,
        "cosine": 0.0,
        "mse": 0.0,
        "pred_norm": 0.0,
        "target_norm": 0.0,
        "norm_ratio": 0.0,
    }

    total_samples = 0

    for batch in loader:
        images = batch["image_embedding"].to(
            device=device,
            dtype=torch.float32,
        )

        targets = batch["voice_prototype"].to(
            device=device,
            dtype=torch.float32,
        )

        actor_ids = batch["actor_id"]

        optimizer.zero_grad(set_to_none=True)

        predictions = model(images)

        loss, loss_info, loss_cosine, loss_mse = compute_m1_loss(
            predictions=predictions,
            targets=targets,
            actor_ids=actor_ids,
            info_criterion=info_criterion,
            cosine_criterion=cosine_criterion,
            lambda_cosine=lambda_cosine,
            lambda_mse=lambda_mse,
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite loss detected during M1 training."
            )

        loss.backward()

        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=max_grad_norm,
            )

        optimizer.step()

        batch_size = images.size(0)
        total_samples += batch_size

        totals["loss"] += loss.item() * batch_size
        totals["infonce"] += loss_info.item() * batch_size
        totals["cosine"] += loss_cosine.item() * batch_size
        totals["mse"] += loss_mse.item() * batch_size

        with torch.no_grad():
            norm_metrics = compute_norm_metrics(
                predictions.detach(),
                targets,
            )

        for key, value in norm_metrics.items():
            totals[key] += value * batch_size

    if total_samples == 0:
        raise ValueError("Training loader is empty.")

    return {
        key: value / total_samples
        for key, value in totals.items()
    }


@torch.no_grad()
def validate(
    model,
    loader,
    device,
    info_criterion=None,
    cosine_criterion=None,
    lambda_cosine=1.0,
    lambda_mse=1.0,
):
    """Evaluate embedding retrieval, losses, and magnitude statistics."""

    model.eval()

    all_predictions = []
    all_targets = []
    all_character_ids = []
    all_actor_ids = []

    for batch in loader:
        images = batch["image_embedding"].to(
            device=device,
            dtype=torch.float32,
        )

        targets = batch["voice_prototype"].to(
            device=device,
            dtype=torch.float32,
        )

        predictions = model(images)

        all_predictions.append(predictions)
        all_targets.append(targets)

        all_character_ids.extend(batch["character_id"])
        all_actor_ids.extend(batch["actor_id"])

    if not all_predictions:
        raise ValueError("Validation loader is empty.")

    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)

    # Original embedding evaluation.
    metrics = evaluate_embeddings(
        predictions=predictions,
        targets=targets,
        query_ids=all_character_ids,
    )

    results = aggregate_metrics(metrics)

    # Additional magnitude metrics.
    results.update(
        compute_norm_metrics(predictions, targets)
    )

    # Compute validation losses when criteria are supplied.
    if info_criterion is not None and cosine_criterion is not None:
        loss, loss_info, loss_cosine, loss_mse = compute_m1_loss(
            predictions=predictions,
            targets=targets,
            actor_ids=all_actor_ids,
            info_criterion=info_criterion,
            cosine_criterion=cosine_criterion,
            lambda_cosine=lambda_cosine,
            lambda_mse=lambda_mse,
        )

        results.update({
            "loss": loss.item(),
            "infonce": loss_info.item(),
            "cosine_loss": loss_cosine.item(),
            "mse": loss_mse.item(),
        })

    return results
