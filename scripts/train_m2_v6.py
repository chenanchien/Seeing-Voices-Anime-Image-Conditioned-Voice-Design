"""Train V6 prototype diffusion; select checkpoints using full validation sampling."""
import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from src.methods.m2.v6 import M2DenoiserV6, PrototypeDiffusionV6, objective_v6, load_v6
from src.methods.m2.v6_data import PrototypeDatasetV6, sha256, write_json
from src.methods.m2.v6_evaluation import evaluate_v6, quality_gate


def save_checkpoint(path, state):
    temporary = path.with_suffix(".tmp.pt")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("src/methods/config/m2_v6.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/m2-v6"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/m2/m2-v6"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training, evaluation = config["training"], config["evaluation"]
    if training["epochs"] < 1 or training["batch_size"] < 2 or evaluation["every_epochs"] < 1:
        raise ValueError("Invalid training/validation configuration")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    torch.manual_seed(training["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    train = PrototypeDatasetV6(args.data_dir, "train")
    val = PrototypeDatasetV6(args.data_dir, "val")
    if set(train.keys) & set(val.keys):
        raise ValueError("Train/validation character overlap")
    data_digest = sha256(args.data_dir / "manifest.json")
    loader = DataLoader(train, batch_size=training["batch_size"], shuffle=True, num_workers=0, drop_last=False)
    model = M2DenoiserV6(**config["model"]).to(device)
    diffusion = PrototypeDiffusionV6(speaker_dim=model.speaker_dim, **config["diffusion"]).to(device)
    diffusion.fit_statistics(train.targets.to(device))  # No held-out tensors participate.
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    start, best_score, best_passed, stale = 1, -float("inf"), -float("inf"), 0
    if args.resume:
        if args.resume.name != "last.pt":
            raise ValueError("Resume from last.pt; use a new experiment for checkpoint fine-tuning")
        if args.output_dir.resolve() != args.resume.resolve().parent:
            raise ValueError("Resume into the checkpoint's original output directory")
        model, diffusion, state = load_v6(args.resume, device)
        if state["config"] != config or state["data_manifest_sha256"] != data_digest:
            raise ValueError("Config/data changed; start a new experiment")
        optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        start, best_score, best_passed, stale = state["epoch"] + 1, state["best_score"], state["best_passed"], state["stale"]
        torch.set_rng_state(state["rng_cpu"])
        if device == "cuda" and state["rng_cuda"]:
            torch.cuda.set_rng_state_all(state["rng_cuda"])
    elif not args.smoke_test and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError("Output exists; use --resume last.pt or a new --output-dir")
    if args.smoke_test:
        model.train()
        images, targets, keys, actors = next(iter(loader))
        count = min(len(images), 8)
        losses = objective_v6(model, diffusion, images[:count].to(device), targets[:count].to(device),
                              list(keys[:count]), list(actors[:count]), **config["objective"])
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"], error_if_nonfinite=True)
        image_grad = model.image_projection[1].weight.grad
        if image_grad is None or image_grad.norm() <= 0:
            raise RuntimeError("Image branch received no training gradient")
        generated = diffusion.sample(model, images[:2].to(device), steps=4)
        if not torch.isfinite(generated).all():
            raise RuntimeError("Non-finite smoke sample")
        print(json.dumps({"smoke_test": "passed", "train_characters": len(train), "val_characters": len(val),
                          "image_gradient_norm": float(image_grad.norm()),
                          "losses": {k: float(v.detach()) for k, v in losses.items()},
                          "note": "No optimizer step; this checks execution, not learned quality."}, indent=2))
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "config.json", config)
    write_json(args.output_dir / "data_audit.json", train.manifest)
    for epoch in range(start, training["epochs"] + 1):
        model.train()
        totals, count = {}, 0
        for images, targets, keys, actors in loader:
            if len(images) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            losses = objective_v6(model, diffusion, images.to(device), targets.to(device), list(keys), list(actors), **config["objective"])
            if not all(torch.isfinite(value) for value in losses.values()):
                raise FloatingPointError("Non-finite V6 loss")
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
            count += len(images)
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) * len(images)
        if not count:
            raise ValueError("No training batches")
        record = {"epoch": epoch, "train": {k: v / count for k, v in totals.items()}}
        improved, passed_improved = False, False
        if epoch % evaluation["every_epochs"] == 0 or epoch == training["epochs"]:
            summary, _, _ = evaluate_v6(model, diffusion, val, evaluation["seeds"], evaluation["steps"],
                                        evaluation["batch_size"], evaluation["cfg_scale"])
            gate = quality_gate(summary, evaluation["thresholds"])
            selection = summary["centered_cosine"] + .1 * summary["mrr"] - .1 * summary["raw_norm_mape"] - .1 * summary["residual_norm_mape"]
            improved = selection > best_score
            passed_improved = gate["passed"] and selection > best_passed
            if improved:
                best_score, stale = selection, 0
            else:
                stale += 1
            if passed_improved:
                best_passed = selection
            record["validation"], record["gate"] = summary, gate
            write_json(args.output_dir / "validation_latest.json", record)
        state = {"architecture": "M2DenoiserV6", "prediction_type": "x0", "config": config,
                 "epoch": epoch, "model_state_dict": model.state_dict(), "diffusion_state_dict": diffusion.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(), "data_manifest_sha256": data_digest,
                 "best_score": best_score, "best_passed": best_passed, "stale": stale,
                 "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all() if device == "cuda" else [],
                 "validation": record.get("validation"), "quality_gate": record.get("gate"),
                 "torch_version": str(torch.__version__)}
        save_checkpoint(args.output_dir / "last.pt", state)
        if improved:
            save_checkpoint(args.output_dir / "best_available.pt", state)
        if passed_improved:
            save_checkpoint(args.output_dir / "best.pt", state)
        with (args.output_dir / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps({"epoch": epoch, "loss": record["train"]["total"],
                          "validation": record.get("validation"), "gate_passed": record.get("gate", {}).get("passed")}), flush=True)
        if stale >= training["patience_evaluations"]:
            print("Early stopping: validation generation score stopped improving", flush=True)
            break
    print("best.pt exists only if all validation quality gates passed. best_available.pt is diagnostic, not a quality guarantee.")


if __name__ == "__main__":
    main()
