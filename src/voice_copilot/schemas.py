from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

StreamMode = Literal["clause_stream", "buffered"]
EventType = Literal[
    "turn_start",
    "llm_token",
    "tts_clause",
    "audio_chunk",
    "barge_in_ack",
    "turn_complete",
    "turn_cancelled",
    "vad_event",
    "error",
]


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class StreamEvent(BaseModel):
    event_type: EventType
    turn_id: int
    timestamp: str = Field(default_factory=utc_now_iso)
    text: str | None = None
    audio_b64: str | None = None
    seq: int = 0
    metrics: dict[str, float | int | str | bool] | None = None


class TurnTelemetry(BaseModel):
    turn_id: int
    mode: StreamMode
    user_text: str
    cancelled_by_barge_in: bool = False
    stt_ms: float = 0.0
    llm_ttft_ms: float = 0.0
    first_clause_ms: float = 0.0
    first_audio_ttfb_ms: float = 0.0
    total_turn_ms: float = 0.0
    barge_in_cancel_ms: float | None = None
    tokens_emitted: int = 0
    clauses_emitted: int = 0
    audio_chunks_emitted: int = 0
    leaked_after_cancel: int = 0
    timestamp: str = Field(default_factory=utc_now_iso)
