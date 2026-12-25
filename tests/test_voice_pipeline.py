from __future__ import annotations

import asyncio
import contextlib

from voice_copilot.audio import SynthesizedPCMTTS, make_pcm_frame
from voice_copilot.chunker import ClauseChunker
from voice_copilot.llm import MockStreamingLLM
from voice_copilot.pipeline import DuplexVoiceSession
from voice_copilot.schemas import StreamEvent
from voice_copilot.vad import EnergyVAD


def test_vad_rejects_short_noise_spike_and_tracks_speech():
    vad = EnergyVAD(energy_threshold=0.02, start_frames=3, end_silence_frames=5)
    quiet = make_pcm_frame(0.001)
    loud = make_pcm_frame(0.2)

    # 2 loud frames must NOT trigger speech_start
    assert vad.process_frame(loud) == "silence"
    assert vad.process_frame(loud) == "silence"
    assert vad.process_frame(quiet) == "silence"

    # 3 consecutive loud frames trigger speech_start
    assert vad.process_frame(loud) == "silence"
    assert vad.process_frame(loud) == "silence"
    assert vad.process_frame(loud) == "speech_start"
    assert vad.is_speaking is True

    # 5 quiet frames end speech
    for _ in range(4):
        assert vad.process_frame(quiet) == "speech_active"
    assert vad.process_frame(quiet) == "speech_end"
    assert vad.is_speaking is False


def test_clause_chunker_flushes_on_punctuation_boundaries():
    chunker = ClauseChunker(min_clause_chars=20)
    emitted: list[str] = []
    for tok in ["Hello world, ", "this is a full sentence. ", "Second part"]:
        emitted.extend(chunker.push(tok))
    tail = chunker.flush()
    assert len(emitted) >= 1
    assert "full sentence." in emitted[0]
    assert tail == "Second part"


def test_clause_streaming_reduces_first_audio_ttfb_vs_buffered():
    async def _run() -> tuple[float, float]:
        llm = MockStreamingLLM(token_delay_s=0.008)
        tts = SynthesizedPCMTTS(chunk_delay_s=0.004)
        s_buf = DuplexVoiceSession(llm=llm, tts=tts)
        s_str = DuplexVoiceSession(llm=llm, tts=tts)

        async def _noop(_: StreamEvent) -> None:
            return None

        t_buf = await (await s_buf.start_turn("hello", _noop, mode="buffered"))
        t_str = await (await s_str.start_turn("hello", _noop, mode="clause_stream"))
        return t_buf.first_audio_ttfb_ms, t_str.first_audio_ttfb_ms

    buf_ttfb, str_ttfb = asyncio.run(_run())
    assert str_ttfb < buf_ttfb


def test_barge_in_cancels_in_flight_turn_with_zero_leaks():
    async def _run() -> tuple[float, int]:
        llm = MockStreamingLLM(token_delay_s=0.015)
        tts = SynthesizedPCMTTS(chunk_delay_s=0.01)
        session = DuplexVoiceSession(llm=llm, tts=tts)
        cancelled = False
        leaks = 0

        async def _sink(ev: StreamEvent) -> None:
            nonlocal leaks
            if cancelled and ev.event_type in ("llm_token", "audio_chunk", "tts_clause"):
                leaks += 1

        task = await session.start_turn("explain barge-in", _sink, mode="clause_stream")
        await asyncio.sleep(0.06)
        cancelled = True
        cancel_ms = await session.barge_in(_sink)
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.03)
        return cancel_ms, leaks

    cancel_ms, leaks = asyncio.run(_run())
    assert cancel_ms < 50.0
    assert leaks == 0
