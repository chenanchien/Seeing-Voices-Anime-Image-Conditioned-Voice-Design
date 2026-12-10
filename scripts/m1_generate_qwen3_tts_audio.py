
import argparse
from pathlib import Path

from src.methods.tts.batch_generation import (
    add_generation_arguments,
    generate_audio_batch,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for M1 audio generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate Qwen3-TTS audio from M1 predicted "
            "character speaker embeddings."
        )
    )

    add_generation_arguments(
        parser,
        default_predictions="outputs/m1/predictions/test.npz",
        default_output_root="outputs/m1/generated_audio",
    )

    parser.add_argument(
        "--prototype-path",
        type=Path,
        default=None,
        help=(
            "Optional prototype archive for speaker norm calibration. "
            "Use a training-only reference archive when possible."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if (
        args.prototype_path is not None
        and not args.prototype_path.is_file()
    ):
        raise FileNotFoundError(args.prototype_path)

    generate_audio_batch(
        args=args,
        method="m1",
        prototype_path=args.prototype_path,
    )


if __name__ == "__main__":
    main()
