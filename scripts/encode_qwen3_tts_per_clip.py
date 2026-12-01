
import argparse
import csv
import time
from pathlib import Path

import numpy as np

from src.methods.tts.qwen_speaker_encoder import QwenSpeakerEncoder


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract per-clip Qwen3-TTS speaker embeddings."
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/processed_voice"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/embeddings/qwen-speaker/per_clip"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=256)

    return parser.parse_args()


def find_audio_files(input_dir):
    """Find WAV files recursively in deterministic order."""
    return sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() == ".wav"
    )


def load_completed_paths(output_dir):
    """Read paths from previously completed shards."""
    completed = set()
    shards = sorted(output_dir.glob("shard_*.npz"))

    for shard in shards:
        with np.load(shard, allow_pickle=False) as data:
            paths = data["paths"].tolist()
            embeddings = data["emb"]

            if embeddings.shape != (len(paths), 2048):
                raise ValueError(f"Corrupted shard: {shard}")

            if any(path in completed for path in paths):
                raise ValueError(f"Duplicate paths found in {shard}")

            completed.update(paths)

    return completed, len(shards)


def save_shard(output_dir, index, paths, embeddings):
    """Atomically save a shard of speaker embeddings."""
    output_path = output_dir / f"shard_{index:05d}.npz"
    temp_path = output_dir / f"shard_{index:05d}.tmp.npz"

    vectors = np.stack(embeddings).astype(np.float32)

    np.savez_compressed(
        temp_path,
        paths=np.asarray(paths, dtype=str),
        emb=vectors,
    )

    temp_path.replace(output_path)

    print(f"[SAVED] {output_path} | {vectors.shape}")

    return output_path


def main():
    args = parse_args()

    if args.shard_size <= 0:
        raise ValueError("--shard-size must be positive.")

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")

    if not args.input_dir.is_dir():
        raise FileNotFoundError(args.input_dir)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = find_audio_files(args.input_dir)

    print("Total WAV files:", len(audio_files))

    if not audio_files:
        raise ValueError("No WAV files found.")

    completed, shard_index = load_completed_paths(args.output_dir)

    pending = [
        path
        for path in audio_files
        if path.relative_to(args.input_dir).as_posix()
        not in completed
    ]

    if args.limit is not None:
        pending = pending[:args.limit]

    print("Previously encoded:", len(completed))
    print("Pending this run:", len(pending))

    if not pending:
        print("No pending WAV files.")
        return

    encoder = QwenSpeakerEncoder(device=args.device)

    shard_paths = []
    shard_embeddings = []
    failed = []
    start = time.perf_counter()

    for index, audio_path in enumerate(pending, start=1):
        relative_path = audio_path.relative_to(
            args.input_dir
        ).as_posix()

        try:
            embedding = encoder.encode(audio_path)

        except Exception as exc:
            print(
                f"[ERROR] {relative_path}: "
                f"{type(exc).__name__}: {exc}"
            )
            failed.append(
                (relative_path, type(exc).__name__, str(exc))
            )
            continue

        shard_paths.append(relative_path)
        shard_embeddings.append(embedding)

        if len(shard_paths) >= args.shard_size:
            save_shard(
                args.output_dir,
                shard_index,
                shard_paths,
                shard_embeddings,
            )
            shard_index += 1
            shard_paths = []
            shard_embeddings = []

        if index % 25 == 0 or index == len(pending):
            elapsed = time.perf_counter() - start
            rate = index / elapsed

            print(
                f"[{index}/{len(pending)}] "
                f"{rate:.2f} files/sec | "
                f"{elapsed:.1f}s elapsed"
            )

    if shard_paths:
        save_shard(
            args.output_dir,
            shard_index,
            shard_paths,
            shard_embeddings,
        )

    if failed:
        error_path = args.output_dir / "failed.csv"

        with error_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as file:
            writer = csv.writer(file)
            writer.writerow(["path", "error_type", "message"])
            writer.writerows(failed)

        print("Failed files:", len(failed))
        print("Error report:", error_path)

    elapsed = time.perf_counter() - start

    print("\n=== ENCODING COMPLETE ===")
    print("Processed this run:", len(pending))
    print("Failed:", len(failed))
    print(f"Elapsed: {elapsed:.2f}s")
    print("Output directory:", args.output_dir)


if __name__ == "__main__":
    main()
