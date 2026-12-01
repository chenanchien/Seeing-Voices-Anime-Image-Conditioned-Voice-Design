
import argparse

from src.methods.tts.batch_generation import (
    add_generation_arguments,
    generate_audio_batch,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for M2 audio generation."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate Qwen3-TTS audio from M2 diffusion "
            "speaker embedding predictions."
        )
    )

    add_generation_arguments(
        parser,
        default_predictions="outputs/m2/predictions/test_pilot.npz",
        default_output_root="outputs/m2/generated_audio",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # M2 sampling already restores the native Qwen embedding scale.
    # Do not apply an additional prototype norm calibration.
    generate_audio_batch(
        args=args,
        method="m2",
        prototype_path=None,
    )


if __name__ == "__main__":
    main()
