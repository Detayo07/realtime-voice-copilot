from __future__ import annotations

import os
import random
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "mock"] = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    sample_rate: int = 16000
    frame_ms: int = 20
    vad_energy_threshold: float = 0.02
    vad_start_frames: int = 3
    vad_end_silence_frames: int = 12

    min_clause_chars: int = 24

    telemetry_log_path: Path = Path("artifacts/voice_telemetry.jsonl")
    seed: int = 42


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
