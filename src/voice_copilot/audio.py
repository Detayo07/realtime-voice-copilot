from __future__ import annotations

import asyncio
import base64
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

import numpy as np


class BaseTTSAdapter(ABC):
    @abstractmethod
    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        """Yield PCM-16 audio chunks for a speakable text clause."""
        yield b""  # pragma: no cover


class SynthesizedPCMTTS(BaseTTSAdapter):
    """Lightweight streaming PCM-16 TTS adapter (no external paid TTS key required).

    Produces deterministic 16kHz PCM-16 audio frames in 20ms chunks with a tiny
    synthesis yield per chunk so real-time WebSocket streaming and barge-in
    cancellation behave identically to a hosted streaming TTS service.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        chunk_delay_s: float = 0.008,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.chunk_delay_s = chunk_delay_s
        self.samples_per_frame = int(sample_rate * frame_ms / 1000)

    async def synthesize_stream(self, text: str) -> AsyncIterator[bytes]:
        # Proportional chunk count (1 chunk per ~12 chars, min 2, max 12 per clause)
        num_chunks = max(2, min(12, len(text) // 12 + 1))
        t = np.arange(self.samples_per_frame, dtype=np.float32) / self.sample_rate
        freq = 220.0 + (sum(ord(c) for c in text[:8]) % 180)
        tone = (0.18 * np.sin(2.0 * np.pi * freq * t) * 32767.0).astype(np.int16)
        pcm_bytes = tone.tobytes()

        for _ in range(num_chunks):
            if self.chunk_delay_s > 0:
                await asyncio.sleep(self.chunk_delay_s)
            yield pcm_bytes


def encode_audio_b64(pcm_bytes: bytes) -> str:
    return base64.b64encode(pcm_bytes).decode("ascii")


def make_pcm_frame(amplitude: float, sample_rate: int = 16000, frame_ms: int = 20) -> bytes:
    """Helper to synthesize a single 20ms PCM-16 frame for VAD tests/benchmarks."""
    n = int(sample_rate * frame_ms / 1000)
    t = np.arange(n, dtype=np.float32) / sample_rate
    wave = (amplitude * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    return wave.tobytes()
