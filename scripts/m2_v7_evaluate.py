"""Evaluate V7 from pure noise and export native Qwen predictions for existing TTS."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from src.methods.m2.v7 import load_v7
from src.methods.m2.v7_data import CharacterDataV7, sha256, write_json
from src.methods.m2.v7_evaluation import evaluate_v7, quality_gate_v7


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/m2-v7"))
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--cfg-scale", type=float)
    parser.add_argument("--eta", type=float, help="Override sampler stochasticity in [0, 1]")
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    model, diffusion, checkpoint = load_v7(args.checkpoint, device)
    if args.eta is not None:
        if not 0 <= args.eta <= 1:
            parser.error("--eta must be in [0, 1]")
        diffusion.eta = args.eta
    if sha256(args.data_dir / "manifest.json") != checkpoint["data_manifest_sha256"]:
        raise ValueError("Prepared data differs from the checkpoint audit")
    dataset = CharacterDataV7(args.data_dir, args.split)
    config = checkpoint["config"]["evaluation"]
    seeds = args.seeds if args.seeds is not None else config["seeds"]
    summary, rows, embeddings = evaluate_v7(model, diffusion, dataset, seeds,
        args.steps if args.steps is not None else config["steps"], config["batch_size"],
        args.cfg_scale if args.cfg_scale is not None else config["cfg_scale"])
    summary["gate"] = quality_gate_v7(summary, config["thresholds"])
    summary["split"] = args.split
    summary["coverage"] = dataset.manifest["splits"][args.split]
    summary["checkpoint_sha256"] = sha256(args.checkpoint)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Existing m2_generate_qwen3_tts_audio.py expects keys, emb, sample_ids.
    np.savez_compressed(args.output_dir / f"{args.split}.npz", keys=np.tile(np.asarray(dataset.keys), len(seeds)),
                        emb=embeddings.reshape(-1, model.speaker_dim), sample_ids=np.repeat(np.arange(len(seeds)), len(dataset)),
                        seeds=np.repeat(seeds, len(dataset)))
    with (args.output_dir / "per_character.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output_dir / "summary.json", summary)
    print(f"Saved {args.split} evaluation; gate passed={summary['gate']['passed']}")


if __name__ == "__main__":
    main()
