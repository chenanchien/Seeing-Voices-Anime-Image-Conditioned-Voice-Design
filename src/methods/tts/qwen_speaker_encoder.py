
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from qwen_tts import Qwen3TTSModel


class QwenSpeakerEncoder:
    """Extract native Qwen3-TTS speaker embeddings from WAV files."""

    def __init__(
        self,
        model_name="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device="cpu",
    ):
        self.device = device

        self.tts = Qwen3TTSModel.from_pretrained(
            model_name,
            device_map=device,
            dtype=torch.float32,
        )

        self.tts.model.eval()
        self.sample_rate = self.tts.model.speaker_encoder_sample_rate

    @torch.inference_mode()
    def encode(self, audio_path: str | Path) -> np.ndarray:
        """Extract a 2048D speaker embedding from a single WAV."""
        waveform, sr = sf.read(
            str(audio_path),
            dtype="float32",
            always_2d=True,
        )

        if waveform.shape[0] == 0:
            raise ValueError(f"Empty audio: {audio_path}")

        # Convert multi-channel audio to mono.
        waveform = waveform.mean(axis=1)

        if not np.isfinite(waveform).all():
            raise ValueError(f"Non-finite audio: {audio_path}")

        # Match the native Qwen speaker encoder sample rate.
        if sr != self.sample_rate:
            waveform = soxr.resample(
                waveform,
                sr,
                self.sample_rate,
            )

        waveform = np.ascontiguousarray(
            waveform,
            dtype=np.float32,
        )

        embedding = self.tts.model.extract_speaker_embedding(
            audio=waveform,
            sr=self.sample_rate,
        )

        embedding = (
            embedding.detach()
            .float()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        if embedding.shape != (2048,):
            raise ValueError(
                f"Unexpected speaker embedding shape: {embedding.shape}"
            )

        if not np.isfinite(embedding).all():
            raise ValueError(
                f"Non-finite embedding: {audio_path}"
            )

        return embedding
