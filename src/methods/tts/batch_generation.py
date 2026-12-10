
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from src.methods.tts.prompts import (
    DEFAULT_PROMPTS_PATH,
    load_tts_prompts,
)
from src.methods.tts.qwen_inference import QwenSpeakerInference


def add_generation_arguments(
    parser: argparse.ArgumentParser,
    default_predictions: str,
    default_output_root: str,
) -> None:
    """Add common arguments for M1 and M2 audio generation."""
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path(default_predictions),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--default-output-root",
        type=Path,
        default=Path(default_output_root),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=DEFAULT_PROMPTS_PATH,
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=5,
        help="Number of prompts to use; 0 means all prompts.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of characters; 0 means all.",
    )
    parser.add_argument(
        "--char-uid",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )


def load_prediction_archive(
    path: Path,
    method: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load generated speaker embeddings from an M1 or M2 NPZ."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        if "keys" not in data or "emb" not in data:
            raise ValueError("Prediction NPZ must contain keys and emb.")

        keys = np.asarray(data["keys"]).astype(str)
        embeddings = np.asarray(data["emb"], dtype=np.float32)

        if method == "m2":
            if "sample_ids" not in data:
                raise ValueError(
                    "M2 predictions must contain sample_ids."
                )
            sample_ids = np.asarray(
                data["sample_ids"],
                dtype=np.int32,
            )
        else:
            sample_ids = np.zeros(len(keys), dtype=np.int32)

    if keys.ndim != 1:
        raise ValueError("keys must have shape (N,).")

    if embeddings.shape != (len(keys), 2048):
        raise ValueError(
            f"Expected embeddings ({len(keys)}, 2048), "
            f"got {embeddings.shape}."
        )

    if sample_ids.shape != (len(keys),):
        raise ValueError("sample_ids must have shape (N,).")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite speaker embeddings detected.")

    norms = np.linalg.norm(embeddings, axis=1)

    if np.any(norms <= 0):
        raise ValueError("Zero-norm speaker embeddings detected.")

    identities = list(zip(keys.tolist(), sample_ids.tolist()))

    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate character/sample IDs detected.")

    return keys, embeddings, sample_ids


def safe_character_name(char_uid: str) -> str:
    """Create a stable, filesystem-safe character directory name."""
    readable = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        char_uid,
    ).strip("_")[:90]

    suffix = hashlib.sha1(
        char_uid.encode("utf-8")
    ).hexdigest()[:8]

    return f"{readable}_{suffix}"


def select_prompts(args: argparse.Namespace) -> list[dict]:
    """Load prompts from the shared JSON configuration."""
    prompts = load_tts_prompts(args.prompts_file)

    if args.num_prompts < 0:
        raise ValueError("--num-prompts must be >= 0.")

    if args.num_prompts > 0:
        if args.num_prompts > len(prompts):
            raise ValueError(
                f"Requested {args.num_prompts} prompts, "
                f"but only {len(prompts)} are available."
            )
        prompts = prompts[:args.num_prompts]

    return prompts


def select_indices(
    keys: np.ndarray,
    char_uid: str | None,
    limit: int,
) -> list[int]:
    """Select character indices without truncating M2 samples."""
    if limit < 0:
        raise ValueError("--limit must be >= 0.")

    indices = [
        i for i, key in enumerate(keys)
        if char_uid is None or key == char_uid
    ]

    if not indices:
        raise ValueError(
            f"No matching character found: {char_uid!r}"
        )

    if limit > 0:
        selected_characters = set()
        limited_indices = []

        for index in indices:
            uid = str(keys[index])

            if uid not in selected_characters:
                if len(selected_characters) >= limit:
                    break
                selected_characters.add(uid)

            limited_indices.append(index)

        indices = limited_indices

    return indices


def generate_audio_batch(
    args: argparse.Namespace,
    method: str,
    prototype_path: Path | None = None,
) -> None:
    """Generate Qwen3-TTS WAVs from saved M1 or M2 predictions."""
    if method not in {"m1", "m2"}:
        raise ValueError("method must be m1 or m2.")

    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be >= 1.")

    keys, embeddings, sample_ids = load_prediction_archive(
        args.predictions,
        method,
    )

    prompts = select_prompts(args)
    selected_indices = select_indices(
        keys,
        args.char_uid,
        args.limit,
    )

    split_name = args.predictions.stem

    if args.output_dir is None:
        calibration_name = (
            "calibrated" if prototype_path is not None else "raw"
        )
        output_dir = (
            args.default_output_root
            / calibration_name
            / split_name
        )
    else:
        output_dir = args.output_dir

    tasks = []

    for index in selected_indices:
        char_uid = str(keys[index])
        sample_id = int(sample_ids[index])

        character_dir = (
            output_dir / safe_character_name(char_uid)
        )

        if method == "m2":
            character_dir = (
                character_dir / f"sample_{sample_id:03d}"
            )

        for prompt in prompts:
            audio_path = character_dir / f"{prompt['id']}.wav"

            if audio_path.exists() and not args.overwrite:
                continue

            tasks.append((index, prompt, audio_path))

    print(f"\n=== {method.upper()} QWEN3-TTS GENERATION ===")
    print(f"Predictions: {args.predictions}")
    print(f"Selected embedding rows: {len(selected_indices)}")
    print(f"Prompts: {len(prompts)}")
    print(f"Pending WAV files: {len(tasks)}")
    print(f"Output: {output_dir}")

    if prototype_path is not None:
        print(f"Norm calibration: {prototype_path}")
    else:
        print("Norm calibration: disabled")

    if not tasks:
        print("All requested WAV files already exist.")
        return

    # Load the TTS model only when generation is needed.
    tts = QwenSpeakerInference(device=args.device)

    for task_number, (index, prompt, audio_path) in enumerate(
        tasks, start=1
    ):
        char_uid = str(keys[index])
        sample_id = int(sample_ids[index])
        embedding = embeddings[index]

        audio_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"[{task_number}/{len(tasks)}] "
            f"{char_uid} | sample={sample_id} | "
            f"prompt={prompt['id']}",
            flush=True,
        )

        tts.generate(
            speaker_embedding=embedding,
            text=prompt["text"],
            output_path=audio_path,
            language="Japanese",
            prototype_path=prototype_path,
            max_new_tokens=args.max_new_tokens,
        )

        if not audio_path.is_file():
            raise RuntimeError(
                f"TTS did not create: {audio_path}"
            )

        if audio_path.stat().st_size == 0:
            raise RuntimeError(
                f"TTS created an empty WAV file: {audio_path}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    run_info = {
        "method": method,
        "predictions": str(args.predictions),
        "prompts_file": str(args.prompts_file),
        "prompts": prompts,
        "selected_embedding_rows": len(selected_indices),
        "prototype_path": (
            str(prototype_path)
            if prototype_path is not None
            else None
        ),
        "max_new_tokens": args.max_new_tokens,
        "device": args.device,
    }

    with (output_dir / "generation_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(run_info, file, ensure_ascii=False, indent=2)

    print("\nGeneration complete.", flush=True)
    print(f"Saved to: {output_dir}", flush=True)
