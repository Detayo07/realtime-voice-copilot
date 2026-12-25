from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from voice_copilot.audio import BaseTTSAdapter, encode_audio_b64
from voice_copilot.chunker import ClauseChunker
from voice_copilot.llm import BaseStreamingLLM
from voice_copilot.schemas import StreamEvent, StreamMode, TurnTelemetry

EventSink = Callable[[StreamEvent], Awaitable[None]]


class DuplexVoiceSession:
    """Full-duplex streaming session with epoch-gated asyncio barge-in cancellation."""

    def __init__(
        self,
        llm: BaseStreamingLLM,
        tts: BaseTTSAdapter,
        min_clause_chars: int = 24,
        telemetry_path: Path | None = None,
    ) -> None:
        self.llm = llm
        self.tts = tts
        self.min_clause_chars = min_clause_chars
        self.telemetry_path = telemetry_path
        if self.telemetry_path is not None:
            self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)

        self._turn_counter = 0
        self._active_turn_id = 0
        self._active_task: asyncio.Task[TurnTelemetry] | None = None
        self._cancelled_turns: set[int] = set()
        self.history: list[TurnTelemetry] = []

    @property
    def is_responding(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    async def start_turn(
        self,
        user_text: str,
        sink: EventSink,
        mode: StreamMode = "clause_stream",
        stt_ms: float = 0.0,
    ) -> asyncio.Task[TurnTelemetry]:
        # Starting a new turn while another is active automatically triggers barge-in
        if self.is_responding:
            await self.barge_in(sink)

        self._turn_counter += 1
        turn_id = self._turn_counter
        self._active_turn_id = turn_id

        task = asyncio.create_task(
            self._run_turn(
                turn_id=turn_id,
                user_text=user_text,
                sink=sink,
                mode=mode,
                stt_ms=stt_ms,
            )
        )
        self._active_task = task
        return task

    async def barge_in(self, sink: EventSink) -> float:
        """Cancel any in-flight LLM + TTS turn immediately and return cancel latency (ms)."""
        t0 = time.perf_counter()
        turn_id = self._active_turn_id
        self._cancelled_turns.add(turn_id)
        self._active_turn_id += 1  # Bump epoch so stale callbacks cannot emit

        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        cancel_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if self.history and self.history[-1].turn_id == turn_id:
            self.history[-1].barge_in_cancel_ms = cancel_ms

        await sink(
            StreamEvent(
                event_type="barge_in_ack",
                turn_id=turn_id,
                metrics={"barge_in_cancel_ms": cancel_ms},
            )
        )
        return cancel_ms

    async def _emit_if_current(
        self,
        turn_id: int,
        event: StreamEvent,
        sink: EventSink,
        telemetry: TurnTelemetry,
    ) -> bool:
        if turn_id in self._cancelled_turns or turn_id != self._active_turn_id:
            telemetry.leaked_after_cancel += 1
            return False
        await sink(event)
        return True

    async def _run_turn(
        self,
        turn_id: int,
        user_text: str,
        sink: EventSink,
        mode: StreamMode,
        stt_ms: float,
    ) -> TurnTelemetry:
        t_start = time.perf_counter()
        telemetry = TurnTelemetry(turn_id=turn_id, mode=mode, user_text=user_text, stt_ms=stt_ms)
        chunker = ClauseChunker(min_clause_chars=self.min_clause_chars)
        audio_seq = 0
        clause_seq = 0
        full_buffer: list[str] = []

        await self._emit_if_current(
            turn_id,
            StreamEvent(event_type="turn_start", turn_id=turn_id, text=user_text),
            sink,
            telemetry,
        )

        async def _speak_clause(clause_text: str) -> None:
            nonlocal audio_seq, clause_seq
            clause_seq += 1
            telemetry.clauses_emitted += 1
            if telemetry.first_clause_ms == 0.0:
                telemetry.first_clause_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            await self._emit_if_current(
                turn_id,
                StreamEvent(
                    event_type="tts_clause",
                    turn_id=turn_id,
                    text=clause_text,
                    seq=clause_seq,
                ),
                sink,
                telemetry,
            )
            async for pcm in self.tts.synthesize_stream(clause_text):
                if turn_id in self._cancelled_turns or turn_id != self._active_turn_id:
                    raise asyncio.CancelledError
                audio_seq += 1
                telemetry.audio_chunks_emitted += 1
                if telemetry.first_audio_ttfb_ms == 0.0:
                    telemetry.first_audio_ttfb_ms = round(
                        (time.perf_counter() - t_start) * 1000.0, 2
                    )
                await self._emit_if_current(
                    turn_id,
                    StreamEvent(
                        event_type="audio_chunk",
                        turn_id=turn_id,
                        audio_b64=encode_audio_b64(pcm),
                        seq=audio_seq,
                    ),
                    sink,
                    telemetry,
                )

        try:
            async for token in self.llm.stream(user_text):
                if turn_id in self._cancelled_turns or turn_id != self._active_turn_id:
                    raise asyncio.CancelledError
                telemetry.tokens_emitted += 1
                if telemetry.llm_ttft_ms == 0.0:
                    telemetry.llm_ttft_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                await self._emit_if_current(
                    turn_id,
                    StreamEvent(
                        event_type="llm_token",
                        turn_id=turn_id,
                        text=token,
                        seq=telemetry.tokens_emitted,
                    ),
                    sink,
                    telemetry,
                )

                if mode == "clause_stream":
                    for clause in chunker.push(token):
                        await _speak_clause(clause)
                else:
                    full_buffer.append(token)

            if mode == "clause_stream":
                rem = chunker.flush()
                if rem:
                    await _speak_clause(rem)
            else:
                full_text = "".join(full_buffer).strip()
                if full_text:
                    await _speak_clause(full_text)

            telemetry.total_turn_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            self._record_telemetry(telemetry)
            await self._emit_if_current(
                turn_id,
                StreamEvent(
                    event_type="turn_complete",
                    turn_id=turn_id,
                    metrics=telemetry.model_dump(
                        include={
                            "llm_ttft_ms",
                            "first_clause_ms",
                            "first_audio_ttfb_ms",
                            "total_turn_ms",
                            "tokens_emitted",
                            "clauses_emitted",
                            "audio_chunks_emitted",
                        }
                    ),
                ),
                sink,
                telemetry,
            )
            return telemetry

        except asyncio.CancelledError:
            telemetry.cancelled_by_barge_in = True
            telemetry.total_turn_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            self._record_telemetry(telemetry)
            with contextlib.suppress(Exception):
                await sink(
                    StreamEvent(
                        event_type="turn_cancelled",
                        turn_id=turn_id,
                        metrics={"total_turn_ms": telemetry.total_turn_ms},
                    )
                )
            raise

    def _record_telemetry(self, telemetry: TurnTelemetry) -> None:
        self.history.append(telemetry)
        if self.telemetry_path is not None:
            with self.telemetry_path.open("a", encoding="utf-8") as fh:
                fh.write(telemetry.model_dump_json() + "\n")
