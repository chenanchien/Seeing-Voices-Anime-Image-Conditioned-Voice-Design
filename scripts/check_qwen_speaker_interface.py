
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel
from qwen_tts.inference.qwen3_tts_model import (
    VoiceClonePromptItem,
)


ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

OUTPUT_DIR = ROOT / "outputs" / "qwen_interface"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ref-audio",
        type=Path,
        required=True,
        help="Path to reference speech WAV",
    )

    parser.add_argument(
        "--text",
        type=str,
        default="こんにちは、今日はいい天気ですね。",
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
    )

    args = parser.parse_args()

    # -----------------------------
    # 1. Check reference audio
    # -----------------------------
    ref_audio = args.ref_audio.resolve()

    if not ref_audio.is_file():
        raise FileNotFoundError(
            f"Reference audio not found: {ref_audio}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------
    # 2. Select device
    # -----------------------------
    if args.device == "auto":
        device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but not available."
            )
        device = "cuda:0"
    else:
        device = "cpu"

    dtype = (
        torch.float16
        if device.startswith("cuda")
        else torch.float32
    )

    print("\n===== ENVIRONMENT =====")
    print("Device:", device)
    print("Dtype:", dtype)
    print("Torch version:", torch.__version__)

    if device.startswith("cuda"):
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    # -----------------------------
    # 3. Load Qwen3-TTS-Base
    # -----------------------------
    print("\nLoading Qwen3-TTS-Base...")

    tts = Qwen3TTSModel.from_pretrained(
        MODEL_ID,
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )

    tts.model.eval()

    print("Model loaded.")
    print("Model type:", tts.model.tts_model_type)

    if tts.model.tts_model_type != "base":
        raise ValueError(
            "This test requires Qwen3-TTS-Base."
        )

    # -----------------------------
    # 4. Extract speaker embedding
    # -----------------------------
    print("\nExtracting Qwen speaker embedding...")

    with torch.inference_mode():
        prompts = tts.create_voice_clone_prompt(
            ref_audio=str(ref_audio),
            x_vector_only_mode=True,
        )

    if len(prompts) != 1:
        raise ValueError(
            f"Expected 1 prompt, got {len(prompts)}"
        )

    speaker_embedding = prompts[0].ref_spk_embedding

    if speaker_embedding is None:
        raise ValueError(
            "Failed to extract speaker embedding."
        )

    if not torch.isfinite(speaker_embedding).all():
        raise ValueError(
            "Speaker embedding contains NaN or Inf."
        )

    print(
        "Embedding shape:",
        tuple(speaker_embedding.shape),
    )

    print(
        "Embedding dtype:",
        speaker_embedding.dtype,
    )

    print(
        "Embedding norm:",
        speaker_embedding.float().norm().item(),
    )

    # Save embedding for later inspection
    embedding_path = (
        OUTPUT_DIR / "qwen_speaker_embedding.pt"
    )

    torch.save(
        speaker_embedding.detach().float().cpu(),
        embedding_path,
    )

    # -----------------------------
    # 5. Manual speaker injection
    # -----------------------------
    print("\nCreating manual speaker prompt...")

    manual_prompt = VoiceClonePromptItem(
        ref_code=None,
        ref_spk_embedding=speaker_embedding,
        x_vector_only_mode=True,
        icl_mode=False,
        ref_text=None,
    )

    # -----------------------------
    # 6. Generate speech
    # -----------------------------
    print("\nGenerating Japanese speech...")

    with torch.inference_mode():
        wavs, sample_rate = tts.generate_voice_clone(
            text=args.text,
            language="Japanese",
            voice_clone_prompt=[manual_prompt],
            max_new_tokens=args.max_new_tokens,
        )

    # -----------------------------
    # 7. Validate output
    # -----------------------------
    if len(wavs) == 0:
        raise ValueError(
            "No audio generated."
        )

    audio = np.asarray(
        wavs[0],
        dtype=np.float32,
    )

    if audio.size == 0:
        raise ValueError(
            "Generated audio is empty."
        )

    if not np.isfinite(audio).all():
        raise ValueError(
            "Generated audio contains NaN/Inf."
        )

    # -----------------------------
    # 8. Save generated audio
    # -----------------------------
    output_path = (
        OUTPUT_DIR / "speaker_vector_test.wav"
    )

    sf.write(
        str(output_path),
        audio,
        sample_rate,
    )

    duration = len(audio) / sample_rate

    # -----------------------------
    # 9. Summary
    # -----------------------------
    print("\n===== QWEN INTERFACE TEST =====")

    print("Device:", device)

    print(
        "Speaker embedding:",
        tuple(speaker_embedding.shape),
    )

    print(
        "Embedding file:",
        embedding_path,
    )

    print(
        "Generated sample rate:",
        sample_rate,
    )

    print(
        "Audio duration:",
        round(duration, 2),
        "seconds",
    )

    print(
        "Generated audio:",
        output_path,
    )

    print("\nSUCCESS")


if __name__ == "__main__":
    main()
