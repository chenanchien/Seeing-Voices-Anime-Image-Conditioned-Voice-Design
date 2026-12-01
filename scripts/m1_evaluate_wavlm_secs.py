"""Run full-test M1 image -> Qwen WAV -> WavLM-SV evaluation."""
import argparse
import csv
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from src.methods.evaluation.m1_end_to_end import (
    WavLMExtractor, digest, fingerprint, prepare, reusable_wav, save_archive,
    score, seed_everything, task_seed, unit, valid_audio, write_json,
)
from src.methods.tts.prompts import load_tts_prompts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/m1-v2/best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/m1/evaluation"))
    parser.add_argument("--prompts-file", type=Path, default=Path("src/methods/config/tts_eval_prompts.json"))
    parser.add_argument("--num-prompts", type=int, default=5, help="First N fixed prompts, 0=all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--stage", choices=["prepare", "generate", "evaluate", "all"], default="all")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1 or args.num_prompts < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid batch size, token limit, prompt count or seed")
    root = args.root.resolve()
    def rooted(path):
        return path if path.is_absolute() else root / path
    checkpoint, output = rooted(args.checkpoint), rooted(args.output_dir)
    prompts = load_tts_prompts(rooted(args.prompts_file))
    if args.num_prompts > len(prompts):
        parser.error("Not enough prompts in prompts file")
    if args.num_prompts:
        prompts = prompts[:args.num_prompts]
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    seed_everything(args.seed)
    keys, splits, images, groundtruth, audit = prepare(root, checkpoint, output)
    from src.methods.m1.inference import load_m1
    model = load_m1(checkpoint, device)
    batches = []
    with torch.inference_mode():
        for start in range(0, len(keys), args.batch_size):
            batch = torch.as_tensor(images[start:start + args.batch_size], dtype=torch.float32, device=device)
            batches.append(model(batch).float().cpu().numpy())
    predictions = np.concatenate(batches)
    if predictions.shape != (len(keys), 2048):
        raise ValueError("M1 did not produce native Qwen 2048D predictions")
    unit(predictions)  # Validate without normalizing speaker conditioning.
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    settings = {"schema": 1, "inputs": audit["input_sha256"], "prompts": prompts, "seed": args.seed,
                "device": device, "batch_size": args.batch_size, "max_new_tokens": args.max_new_tokens,
                "language": "Japanese", "calibration": None,
                "qwen_model": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
                "wavlm_model": "microsoft/wavlm-base-plus-sv", "wavlm_max_seconds": 15,
                "prediction_sha256": fingerprint(predictions.tolist())}
    source_root = Path(__file__).resolve().parents[1]
    settings["implementation_sha256"] = {
        name: digest(source_root / name) for name in (
            "scripts/m1_evaluate_wavlm_secs.py", "src/methods/evaluation/m1_end_to_end.py",
            "src/embed.py", "src/methods/tts/qwen_inference.py",
            "src/methods/tts/speaker_embedding.py", "src/methods/m1/inference.py",
        )
    }
    run_path = output / "evaluation_config.json"
    if run_path.exists() and json.loads(run_path.read_text(encoding="utf-8")) != settings:
        raise ValueError("Evaluation inputs/settings changed. Use a new --output-dir to avoid stale WAV reuse.")
    write_json(run_path, settings)
    save_archive(output / "predicted_qwen_embeddings.npz", keys, predictions)
    save_archive(output / "groundtruth_wavlm_embeddings.npz", keys, groundtruth)
    print(f"Preflight passed: {len(keys)} test characters, {len(prompts)} prompts each", flush=True)
    if audit.get("cross_split_images"):
        print("Audit note: shared train/validation images exist; see preflight.json. Test images passed disjointness checks.", flush=True)
    if args.stage == "prepare":
        return
    write_json(output / "summary.json", {"status": "incomplete", "stage": args.stage,
                                          "test_total": len(keys)})
    # Runtime versions are separately pinned because prepare can run in the training environment.
    runtime = {}
    for package in ("torch", "numpy", "qwen-tts", "transformers", "soundfile", "soxr"):
        runtime[package] = importlib.metadata.version(package)
    runtime_path = output / "runtime.json"
    if runtime_path.exists() and json.loads(runtime_path.read_text(encoding="utf-8")) != runtime:
        raise ValueError("Runtime versions changed; use a new output directory")
    write_json(runtime_path, runtime)
    tasks = []
    for i, uid in enumerate(keys):
        # Full UID hash avoids collisions and Windows reserved names/non-ASCII paths.
        directory = fingerprint(uid)[:24]
        for prompt in prompts:
            wav = output / "wav" / directory / f"{prompt['id']}.wav"
            seed = task_seed(args.seed, uid, prompt["id"])
            signature = fingerprint([settings, runtime, uid, prompt, seed])
            tasks.append((i, uid, prompt, wav, seed, signature))
    pending = [task for task in tasks if not reusable_wav(task[3], task[5])]
    if pending and args.stage == "evaluate":
        raise ValueError(f"{len(pending)} missing/stale/corrupt WAVs; run --stage generate first")
    if pending:
        from src.methods.tts.qwen_inference import QwenSpeakerInference
        tts = QwenSpeakerInference(device=device)
        dimension = tts.tts.model.config.speaker_encoder_config.enc_dim
        if dimension != predictions.shape[1]:
            raise ValueError(f"Native Qwen speaker dimension {dimension} does not match M1")
        print(f"Qwen Base speaker-only conditioning; native encoder enc_dim={dimension}", flush=True)
        for n, (i, uid, prompt, wav, seed, signature) in enumerate(pending, 1):
            print(f"[{n}/{len(pending)}] {uid} / {prompt['id']}", flush=True)
            wav.parent.mkdir(parents=True, exist_ok=True)
            temporary = wav.with_name(wav.stem + ".partial.wav")
            seed_everything(seed)
            tts.generate(predictions[i], prompt["text"], temporary, language="Japanese",
                         prototype_path=None, max_new_tokens=args.max_new_tokens)
            if not valid_audio(temporary):
                raise ValueError(f"Invalid generated audio: {temporary}")
            temporary.replace(wav)
            write_json(wav.with_suffix(".json"), {"char_uid": uid, "prompt": prompt, "seed": seed,
                       "signature": signature, "wav_sha256": digest(wav)})
        del tts
        if device == "cuda":
            torch.cuda.empty_cache()
    if args.stage == "generate":
        return
    extractor = None
    per_character = [[] for _ in keys]
    wav_paths = [[] for _ in keys]
    for i, uid, prompt, wav, seed, signature in tasks:
        cached = wav.with_suffix(".wavlm.npz")
        cache_signature = fingerprint([signature, digest(wav), runtime, "wavlm-sv-15sec-v1"])
        embedding = None
        if cached.is_file():
            try:
                with np.load(cached, allow_pickle=False) as data:
                    candidate = data["emb"]
                    if str(data["signature"].item()) == cache_signature and candidate.shape == (512,):
                        embedding = unit(candidate)
            except (ValueError, KeyError, OSError):
                pass
        if embedding is None:
            if extractor is None:
                extractor = WavLMExtractor(device)
            embedding = extractor.encode(wav)
            temporary = cached.with_name(cached.name + ".tmp.npz")
            np.savez_compressed(temporary, emb=embedding, signature=cache_signature)
            temporary.replace(cached)
        per_character[i].append(embedding)
        wav_paths[i].append(str(wav))
    generated = np.stack([unit(np.mean(vectors, axis=0)) for vectors in per_character])
    save_archive(output / "generated_wavlm_embeddings.npz", keys, generated)
    rows, summary = score(keys, generated, groundtruth, splits)
    for i, row in enumerate(rows):
        row["num_wavs"] = len(wav_paths[i])
        row["groundtruth_clips"] = len(audit["groundtruth_clip_ids"][keys[i]])
        row["wav_paths"] = json.dumps(wav_paths[i], ensure_ascii=False)
    csv_path = output / "per_character_results.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    summary.update({"status": "complete", "test_total": len(keys), "evaluated": len(rows),
                    "seed": args.seed, "prompts": prompts, "aggregation": "unit mean of unit prompt embeddings per character",
                    "cross_split_images": audit.get("cross_split_images", []),
                    "training_split_provenance": audit["training_split_provenance"]})
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
