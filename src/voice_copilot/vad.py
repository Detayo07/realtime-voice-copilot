from __future__ import annotations

from typing import Literal

import numpy as np

VADSignal = Literal["speech_start", "speech_active", "speech_end", "silence"]


class EnergyVAD:
    """20ms-frame RMS energy Voice Activity Detector with hangover hysteresis.

    Requires ``start_frames`` consecutive voiced frames to trigger ``speech_start``
    (rejecting brief clicks/pops) and ``end_silence_frames`` consecutive quiet
    frames before emitting ``speech_end`` (avoiding mid-word truncation).
    """

    def __init__(
        self,
        energy_threshold: float = 0.02,
        start_frames: int = 3,
        end_silence_frames: int = 12,
    ) -> None:
        self.energy_threshold = energy_threshold
        self.start_frames = start_frames
        self.end_silence_frames = end_silence_frames
        self._in_speech = False
        self._voiced_run = 0
        self._silence_run = 0

    @property
    def is_speaking(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._in_speech = False
        self._voiced_run = 0
        self._silence_run = 0

    @staticmethod
    def frame_rms(pcm16_bytes: bytes) -> float:
        if not pcm16_bytes:
            return 0.0
        samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples * samples)))

    def process_frame(self, pcm16_bytes: bytes) -> VADSignal:
        rms = self.frame_rms(pcm16_bytes)
        is_voiced = rms >= self.energy_threshold

        if not self._in_speech:
            if is_voiced:
                self._voiced_run += 1
                if self._voiced_run >= self.start_frames:
                    self._in_speech = True
                    self._silence_run = 0
                    return "speech_start"
            else:
                self._voiced_run = 0
            return "silence"

        if is_voiced:
            self._silence_run = 0
            return "speech_active"

        self._silence_run += 1
        if self._silence_run >= self.end_silence_frames:
            self._in_speech = False
            self._voiced_run = 0
            self._silence_run = 0
            return "speech_end"
        return "speech_active"
