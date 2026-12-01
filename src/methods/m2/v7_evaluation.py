"""Reuse identity metrics, pairing every stochastic step and checking per-clip scale."""
import hashlib
import numpy as np
import torch

from src.methods.m2.v6_evaluation import evaluate_v6, quality_gate


class PairedSamplingV7:
    def __init__(self, diffusion):
        self.diffusion = diffusion
        self.speaker_mean = diffusion.speaker_mean

    def sample(self, model, images, initial_noise, steps, **kwargs):
        # Each initial row is already seeded by full character ID and evaluation
        # seed. Deriving reverse noises from it makes ALL stochastic draws paired
        # between correct/shuffled/unconditional, independent of batch order.
        rows = []
        for row in initial_noise.cpu():
            seed = int(hashlib.sha256(row.numpy().tobytes()).hexdigest()[:8], 16)
            rows.append(torch.randn(steps - 1, model.speaker_dim, generator=torch.Generator().manual_seed(seed)))
        reverse = torch.stack(rows, dim=1).to(initial_noise.device)
        return self.diffusion.sample(model, images, initial_noise=initial_noise, steps=steps, step_noises=reverse, **kwargs)


@torch.inference_mode()
def evaluate_v7(model, diffusion, dataset, seeds, steps=50, batch_size=64, cfg_scale=1.0):
    if len(seeds) < 2:
        raise ValueError("V7 evaluation requires >=2 distinct seeds to measure diversity")
    summary, rows, generated = evaluate_v6(model, PairedSamplingV7(diffusion), dataset, seeds, steps, batch_size, cfg_scale)
    raw_norms = np.linalg.norm(generated, axis=-1)
    mean = diffusion.speaker_mean.cpu().numpy()
    residual_norms = np.linalg.norm(generated - mean, axis=-1)
    raw_reference = np.asarray(dataset.clip_raw_norm_mean)
    residual_reference = dataset.residual_norm_reference(mean)
    raw_error = np.abs(raw_norms / np.maximum(raw_reference, 1e-8) - 1)
    residual_error = np.abs(residual_norms / np.maximum(residual_reference, 1e-8) - 1)
    for name in ("raw_norm_mape", "raw_norm_relative_error_p90", "residual_norm_mape", "target_raw_norm", "target_residual_norm"):
        summary["prototype_" + name] = summary[name]
    summary.update(raw_norm_mape=float(raw_error.mean()), raw_norm_relative_error_p90=float(np.quantile(raw_error, .9)),
                   residual_norm_mape=float(residual_error.mean()), target_raw_norm=float(raw_reference.mean()),
                   target_residual_norm=float(residual_reference.mean()), norm_reference="per_character_mean_of_real_clip_norms",
                   eta=diffusion.eta, metric_space="Qwen speaker embeddings; NOT synthesized-audio WavLM SECS")
    for i, record in enumerate(summary["per_seed"]):
        record["prototype_raw_norm_mape"] = record["raw_norm_mape"]
        record["raw_norm_mape"] = float(raw_error[i].mean())
        record["residual_norm_mape"] = float(residual_error[i].mean())
    def cosine(a, b):
        return np.sum(a * b, axis=-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-8)
    target = dataset.targets.numpy()
    raw_cos = cosine(generated, target)
    centered_cos = cosine(generated - mean, target - mean)
    summary["mean_qwen_cosine"] = float(raw_cos.mean())
    summary["best_of_k_qwen_cosine"] = float(raw_cos.max(0).mean())
    summary["best_of_k_centered_cosine"] = float(centered_cos.max(0).mean())
    generated_variance = np.var(generated, axis=0, ddof=1).sum(-1)
    real_variance = np.asarray(dataset.clip_variance)
    valid = (np.diff(dataset.offsets) > 1) & (real_variance > 1e-8)
    ratios = generated_variance[valid] / real_variance[valid]
    summary["diversity_valid_characters"] = int(valid.sum())
    summary["diversity_variance_ratio_median"] = float(np.median(ratios)) if len(ratios) else None
    for i, row in enumerate(rows):
        row["prototype_raw_norm_error"] = row["raw_norm_error"]
        row["prototype_residual_norm_error"] = row["residual_norm_error"]
        row["raw_norm_error"], row["residual_norm_error"] = float(raw_error[:, i].mean()), float(residual_error[:, i].mean())
        row["best_of_k_qwen_cosine"] = float(raw_cos[:, i].max())
        row["generated_variance"] = float(generated_variance[i])
        row["real_clip_variance"] = float(real_variance[i])
    train_actors = set(dataset.manifest.get("train_actor_ids", []))
    groups = {}
    for i, ids in enumerate(dataset.actors):
        actors = set(filter(None, ids.split("|")))
        category = "unknown" if not actors else "seen" if actors & train_actors else "unseen"
        rows[i]["actor_seen"] = category
        groups.setdefault(category, []).append(i)
    summary["by_actor_seen"] = {key: {"characters": len(indices),
        "centered_cosine": float(centered_cos[:, indices].mean()),
        "r1": float(np.mean([rows[i]["r1"] for i in indices]))} for key, indices in groups.items()}
    return summary, rows, generated


def quality_gate_v7(summary, thresholds):
    gate = quality_gate(summary, thresholds)
    ratio = summary["diversity_variance_ratio_median"]
    gate["checks"]["diversity"] = ratio is not None and thresholds["min_diversity_ratio"] <= ratio <= thresholds["max_diversity_ratio"]
    gate["passed"] = all(gate["checks"].values())
    return gate
