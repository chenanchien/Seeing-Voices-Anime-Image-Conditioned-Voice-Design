"""Paired full-sampling evaluation; quality gates are never inferred from loss."""
import hashlib

import numpy as np
import torch
from torch.nn import functional as F


def bootstrap_interval(values, seed=771, repetitions=1000):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(repetitions, len(values)))].mean(1)
    return np.quantile(means, [.025, .975]).tolist()


def derangement(n, seed):
    if n < 2:
        raise ValueError("Conditioning audit needs at least two characters")
    rng = np.random.default_rng(seed)
    for _ in range(100):
        order = rng.permutation(n)
        if np.all(order != np.arange(n)):
            return order
    return np.roll(np.arange(n), 1)


def quality_gate(summary, thresholds):
    checks = {
        "raw_norm": summary["raw_norm_mape"] <= thresholds["max_raw_norm_mape"],
        "raw_norm_tail": summary["raw_norm_relative_error_p90"] <= thresholds["max_raw_norm_p90"],
        "residual_norm": summary["residual_norm_mape"] <= thresholds["max_residual_norm_mape"],
        "centered_identity": summary["centered_cosine"] >= thresholds["min_centered_cosine"],
        "shuffle_effect": summary["shuffle_gap"] is not None and summary["shuffle_gap"] >= thresholds["min_condition_gap"],
        "unconditional_effect": summary["unconditional_gap"] >= thresholds["min_condition_gap"],
        "shuffle_ci": summary["shuffle_gap_ci95"] is not None and summary["shuffle_gap_ci95"][0] > 0,
        "unconditional_ci": summary["unconditional_gap_ci95"] is not None and summary["unconditional_gap_ci95"][0] > 0,
        "retrieval_above_chance": summary["r1"] > 1 / summary["characters"],
    }
    return {"passed": all(checks.values()), "checks": checks, "thresholds": thresholds}


@torch.inference_mode()
def evaluate_v6(model, diffusion, dataset, seeds, steps=50, batch_size=64, cfg_scale=1.0):
    if not seeds or len(set(seeds)) != len(seeds) or batch_size < 1:
        raise ValueError("Use nonempty distinct seeds and positive batch size")
    device = next(model.parameters()).device
    n = len(dataset)
    target = dataset.targets.float().cpu()
    mean = diffusion.speaker_mean.cpu()
    centered_target = target - mean
    gallery = F.normalize(centered_target, dim=-1)
    metrics = {k: [] for k in ("raw_cosine", "centered_cosine", "shuffled_cosine", "unconditional_cosine",
                              "raw_norm_error", "residual_norm_error", "r1", "r5", "mrr", "output_change", "raw_norm", "residual_norm")}
    pair_gaps, pair_counts = np.zeros(n), np.zeros(n, dtype=int)
    actor_sets = [set(filter(None, a.split("|"))) for a in dataset.actors]
    generated = []
    for seed in seeds:
        permutation = derangement(n, seed)
        valid_pairs = np.asarray([not bool(actor_sets[i] & actor_sets[j]) for i, j in enumerate(permutation)])
        noise = []
        for uid in dataset.keys:
            local_seed = int(hashlib.sha256(f"{seed}:{uid}".encode()).hexdigest()[:8], 16)
            noise.append(torch.randn(model.speaker_dim, generator=torch.Generator().manual_seed(local_seed)))
        noise = torch.stack(noise)
        outputs = {"correct": [], "shuffled": [], "unconditional": []}
        for start in range(0, n, batch_size):
            stop = min(start + batch_size, n)
            initial = noise[start:stop].to(device)
            for condition in outputs:
                indices = permutation[start:stop] if condition == "shuffled" else np.arange(start, stop)
                images = dataset.images[indices].to(device)
                output = diffusion.sample(model, images, initial_noise=initial, steps=steps, cfg_scale=cfg_scale,
                                          force_unconditional=condition == "unconditional")
                outputs[condition].append(output.cpu())
        outputs = {k: torch.cat(v) for k, v in outputs.items()}
        pred = outputs["correct"]
        residual = pred - mean
        centered = {k: F.cosine_similarity(v - mean, centered_target, dim=-1) for k, v in outputs.items()}
        sim = F.normalize(residual, dim=-1) @ gallery.T
        rank = (sim >= sim.diag()[:, None]).sum(1).float()  # Pessimistic exact ties.
        gap = (centered["correct"] - centered["shuffled"]).numpy()
        pair_gaps[valid_pairs] += gap[valid_pairs]
        pair_counts[valid_pairs] += 1
        values = {
            "raw_cosine": F.cosine_similarity(pred, target, dim=-1),
            "centered_cosine": centered["correct"], "shuffled_cosine": centered["shuffled"],
            "unconditional_cosine": centered["unconditional"],
            "raw_norm_error": (pred.norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-8) - 1).abs(),
            "residual_norm_error": (residual.norm(dim=-1) / centered_target.norm(dim=-1).clamp_min(1e-8) - 1).abs(),
            "r1": (rank <= 1).float(), "r5": (rank <= min(5, n)).float(), "mrr": 1 / rank,
            "output_change": (pred - outputs["shuffled"]).norm(dim=-1),
            "raw_norm": pred.norm(dim=-1), "residual_norm": residual.norm(dim=-1),
        }
        for key, value in values.items():
            metrics[key].append(value.numpy())
        generated.append(pred.numpy())
    arrays = {k: np.stack(v) for k, v in metrics.items()}
    averages = {k: v.mean(0) for k, v in arrays.items()}
    valid = pair_counts > 0
    paired = pair_gaps[valid] / pair_counts[valid]
    unconditional_gap = averages["centered_cosine"] - averages["unconditional_cosine"]
    summary = {"characters": n, "seeds": list(seeds), "steps": steps, "cfg_scale": cfg_scale,
               "gallery": "full_selected_split_centered_by_train_mean", "tie_policy": "pessimistic",
               "raw_cosine": float(averages["raw_cosine"].mean()), "centered_cosine": float(averages["centered_cosine"].mean()),
               "raw_norm_mape": float(averages["raw_norm_error"].mean()),
               "raw_norm_relative_error_p90": float(np.quantile(arrays["raw_norm_error"], .9)),
               "residual_norm_mape": float(averages["residual_norm_error"].mean()),
               "raw_norm": float(averages["raw_norm"].mean()), "target_raw_norm": float(target.norm(dim=-1).mean()),
               "residual_norm": float(averages["residual_norm"].mean()), "target_residual_norm": float(centered_target.norm(dim=-1).mean()),
               "shuffle_gap": float(paired.mean()) if len(paired) else None,
               "shuffle_valid_characters": int(valid.sum()), "shuffle_gap_ci95": bootstrap_interval(paired),
               "unconditional_gap": float(unconditional_gap.mean()), "unconditional_gap_ci95": bootstrap_interval(unconditional_gap),
               "r1": float(averages["r1"].mean()), "r5": float(averages["r5"].mean()), "mrr": float(averages["mrr"].mean()),
               "output_change_l2": float(averages["output_change"].mean()),
               "seed_diversity_l2": float(np.linalg.norm(np.std(np.stack(generated), axis=0), axis=-1).mean()),
               "per_seed": [{"seed": seed, "centered_cosine": float(arrays["centered_cosine"][i].mean()),
                              "raw_norm_mape": float(arrays["raw_norm_error"][i].mean())} for i, seed in enumerate(seeds)]}
    rows = [{"char_uid": uid, **{k: float(v[i]) for k, v in averages.items()},
             "shuffle_gap": float(pair_gaps[i] / pair_counts[i]) if pair_counts[i] else None,
             "shuffle_valid_seeds": int(pair_counts[i])} for i, uid in enumerate(dataset.keys)]
    return summary, rows, np.stack(generated)
