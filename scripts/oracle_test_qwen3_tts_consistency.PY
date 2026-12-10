
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch

from src.methods.tts.prompts import (
    DEFAULT_PROMPTS_PATH,
    load_tts_prompts,
)
from src.methods.tts.qwen_inference import QwenSpeakerInference


def parse_args():
    """Parse arguments for the Oracle speaker consistency test."""
    parser = argparse.ArgumentParser(
        description="Test Qwen3-TTS speaker consistency using real prototypes."
    )

    parser.add_argument(
        "--prototypes",
        type=Path,
        default=Path(
            "data/embeddings/qwen-speaker/speaker_prototypes.npz"
        ),
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=Path("splits/main.csv"),
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
    )
    parser.add_argument(
        "--char-uid",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--prompts-file",
        type=Path,
        default=DEFAULT_PROMPTS_PATH,
    )
    parser.add_argument(
        "--num-repeats",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--num-prompts",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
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
        "--output-dir",
        type=Path,
        default=Path("outputs/oracle/consistency"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def load_oracle_prototypes(path):
    """Read real Qwen speaker prototypes without changing their scale."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        keys = np.asarray(data["keys"]).astype(str)
        embeddings = np.asarray(
            data["emb"],
            dtype=np.float32,
        )

    if keys.ndim != 1:
        raise ValueError("Prototype keys must have shape (N,).")

    if embeddings.shape != (len(keys), 2048):
        raise ValueError(
            f"Unexpected prototype shape: {embeddings.shape}"
        )

    if len(set(keys.tolist())) != len(keys):
        raise ValueError("Duplicate character IDs in prototypes.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite Oracle embeddings.")

    if np.any(np.linalg.norm(embeddings, axis=1) <= 0):
        raise ValueError("Zero-norm Oracle embedding.")

    return dict(zip(keys.tolist(), embeddings))


def select_character(prototypes, split_file, split, char_uid):
    """Select an eligible character with a real speaker prototype."""
    import csv

    if not split_file.is_file():
        raise FileNotFoundError(split_file)

    with split_file.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    eligible = sorted(
        row["char_uid"]
        for row in rows
        if row["split"] == split
        and row["char_uid"] in prototypes
    )

    if char_uid is not None:
        if char_uid not in eligible:
            raise ValueError(
                f"Character {char_uid!r} has no eligible "
                f"Oracle prototype in split {split!r}."
            )
        return char_uid

    if not eligible:
        raise ValueError(
            f"No Oracle prototypes found for split {split!r}."
        )

    return eligible[0]


def safe_character_name(char_uid):
    """Create a stable filesystem-safe character name."""
    readable = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        char_uid,
    ).strip("_")[:90]

    suffix = hashlib.sha1(
        char_uid.encode("utf-8")
    ).hexdigest()[:8]

    return f"{readable}_{suffix}"


def set_generation_seed(seed):
    """Set the seed for a reproducible generation attempt."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()

    if args.num_repeats < 2:
        raise ValueError("--num-repeats must be >= 2.")

    if args.num_prompts < 2:
        raise ValueError("--num-prompts must be >= 2.")

    if args.max_new_tokens < 1:
        raise ValueError("--max-new-tokens must be >= 1.")

    prompts = load_tts_prompts(args.prompts_file)

    if args.num_prompts > len(prompts):
        raise ValueError(
            f"Requested {args.num_prompts} prompts, "
            f"but only {len(prompts)} are available."
        )

    prompts = prompts[:args.num_prompts]

    prototypes = load_oracle_prototypes(args.prototypes)

    char_uid = select_character(
        prototypes,
        args.split_file,
        args.split,
        args.char_uid,
    )

    speaker_embedding = prototypes[char_uid]

    output_dir = (
        args.output_dir
        / args.split
        / safe_character_name(char_uid)
    )

    # Experiment A: repeat exactly the same text.
    same_text_tasks = [
        {
            "experiment": "same_text",
            "name": f"repeat_{index + 1:02d}",
            "text": prompts[0]["text"],
            "seed": args.seed + index,
            "path": (
                output_dir
                / "same_text"
                / f"repeat_{index + 1:02d}.wav"
            ),
        }
        for index in range(args.num_repeats)
    ]

    # Experiment B: use different texts with the same voice embedding.
    different_text_tasks = [
        {
            "experiment": "different_text",
            "name": prompt["id"],
            "text": prompt["text"],
            "seed": args.seed + 1000 + index,
            "path": (
                output_dir
                / "different_text"
                / f"{prompt['id']}.wav"
            ),
        }
        for index, prompt in enumerate(prompts)
    ]

    tasks = same_text_tasks + different_text_tasks

    print("\n=== ORACLE SPEAKER CONSISTENCY TEST ===")
    print(f"Character: {char_uid}")
    print(f"Split: {args.split}")
    print(f"Prototype file: {args.prototypes}")
    print(
        f"Oracle embedding norm: "
        f"{np.linalg.norm(speaker_embedding):.4f}"
    )
    print(f"Same-text repetitions: {args.num_repeats}")
    print(f"Different prompts: {args.num_prompts}")
    print(f"Output: {output_dir}", flush=True)

    pending = [
        task
        for task in tasks
        if args.overwrite or not task["path"].is_file()
    ]

    if pending:
        # Load the frozen TTS model once for both experiments.
        tts = QwenSpeakerInference(device=args.device)

        for index, task in enumerate(pending, start=1):
            output_path = task["path"]
            output_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            set_generation_seed(task["seed"])

            print(
                f"[{index}/{len(pending)}] "
                f"{task['experiment']} | "
                f"{task['name']} | "
                f"seed={task['seed']}",
                flush=True,
            )

            # Use the exact same original-scale Oracle embedding.
            # Do not apply per-vector normalization or calibration.
            tts.generate(
                speaker_embedding=speaker_embedding,
                text=task["text"],
                output_path=output_path,
                language="Japanese",
                prototype_path=None,
                max_new_tokens=args.max_new_tokens,
            )

            if (
                not output_path.is_file()
                or output_path.stat().st_size == 0
            ):
                raise RuntimeError(
                    f"Invalid generated WAV: {output_path}"
                )
    else:
        print("All WAV files already exist; skipping generation.")

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "experiment": "oracle_speaker_consistency",
        "char_uid": char_uid,
        "split": args.split,
        "prototype_file": str(args.prototypes),
        "prototype_norm": float(
            np.linalg.norm(speaker_embedding)
        ),
        "prompts_file": str(args.prompts_file),
        "device": args.device,
        "max_new_tokens": args.max_new_tokens,
        "prototype_normalization": "none",
        "tasks": [
            {
                "experiment": task["experiment"],
                "name": task["name"],
                "text": task["text"],
                "seed": task["seed"],
                "audio_path": str(task["path"]),
            }
            for task in tasks
        ],
    }

    with (output_dir / "experiment_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\nOracle consistency test completed.")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
