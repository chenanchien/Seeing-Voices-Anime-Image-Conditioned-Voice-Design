
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel

from src.methods.tts.speaker_embedding import (
    prepare_speaker_embedding,
)


DEFAULT_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


class QwenSpeakerInference:
    """Generate speech using an externally predicted Qwen speaker embedding."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
    ):
        self.device = device

        dtype = (
            torch.float16
            if device.startswith("cuda")
            else torch.float32
        )

        self.tts = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map=device,
            dtype=dtype,
        )

        self.tts.model.eval()

        if self.tts.model.tts_model_type != "base":
            raise ValueError("Speaker injection requires Qwen3-TTS Base.")

    @torch.inference_mode()
    def generate(
        self,
        speaker_embedding: np.ndarray | torch.Tensor,
        text: str,
        output_path: str | Path,
        language: str = "Japanese",
        prototype_path: str | Path | None = None,
        max_new_tokens: int = 1024,
    ) -> tuple[np.ndarray, int]:
        """Generate a WAV using speaker-embedding-only conditioning."""
        speaker = prepare_speaker_embedding(
            speaker_embedding,
            prototype_path=prototype_path,
        )

        if not text.strip():
            raise ValueError("Text must not be empty.")

        prompt = {
            "ref_code": [None],
            "ref_spk_embedding": [speaker],
            "x_vector_only_mode": [True],
            "icl_mode": [False],
        }

        wavs, sample_rate = self.tts.generate_voice_clone(
            text=text,
            language=language,
            voice_clone_prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

        waveform = np.asarray(wavs[0], dtype=np.float32)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        sf.write(output_path, waveform, sample_rate)

        return waveform, sample_rate
