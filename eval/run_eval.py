"""3-part real-time benchmark: Clause vs Buffered TTFB, Barge-In Cancellation, and VAD."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
from pathlib import Path

import numpy as np

from voice_copilot.audio import SynthesizedPCMTTS, make_pcm_frame
from voice_copilot.config import get_settings, set_global_seed
from voice_copilot.llm import BaseStreamingLLM, GeminiStreamingLLM, MockStreamingLLM
from voice_copilot.pipeline import DuplexVoiceSession
from voice_copilot.schemas import StreamEvent
from voice_copilot.vad import EnergyVAD

BENCHMARK_PROMPTS = [
    "Explain why WebSockets are preferred over polling for voice AI in three short sentences.",
    "Describe how Voice Activity Detection prevents cutting off a speaker mid-sentence.",
    "Explain how Reciprocal Rank Fusion combines dense and lexical search results simply.",
    "Give three practical ways to cut time-to-first-audio in a streaming TTS pipeline.",
    "Explain what asyncio task cancellation does during a voice barge-in event.",
]


async def benchmark_streaming_vs_buffered(llm: BaseStreamingLLM) -> dict:
    tts = SynthesizedPCMTTS(chunk_delay_s=0.008)
    results = {}

    for mode in ("buffered", "clause_stream"):
        session = DuplexVoiceSession(llm=llm, tts=tts, min_clause_chars=24)
        ttfts, ttfbs, totals = [], [], []

        async def _noop_sink(_: StreamEvent) -> None:
            return None

        for prompt in BENCHMARK_PROMPTS:
            task = await session.start_turn(prompt, sink=_noop_sink, mode=mode)  # type: ignore[arg-type]
            tel = await task
            ttfts.append(tel.llm_ttft_ms)
            ttfbs.append(tel.first_audio_ttfb_ms)
            totals.append(tel.total_turn_ms)

        results[mode] = {
            "runs": len(BENCHMARK_PROMPTS),
            "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 1),
            "first_audio_ttfb_p50_ms": round(float(np.percentile(ttfbs, 50)), 1),
            "first_audio_ttfb_p95_ms": round(float(np.percentile(ttfbs, 95)), 1),
            "total_turn_p50_ms": round(float(np.percentile(totals, 50)), 1),
        }

    buf_ttfb = results["buffered"]["first_audio_ttfb_p50_ms"]
    str_ttfb = results["clause_stream"]["first_audio_ttfb_p50_ms"]
    results["ttfb_reduction_ms"] = round(buf_ttfb - str_ttfb, 1)
    results["ttfb_reduction_pct"] = (
        round((1.0 - str_ttfb / buf_ttfb) * 100.0, 1) if buf_ttfb > 0 else 0.0
    )
    return results


async def benchmark_barge_in(runs: int = 10) -> dict:
    """Stress-test mid-stream barge-in cancellation latency and post-cancel leak rate."""
    llm = MockStreamingLLM(token_delay_s=0.012)
    tts = SynthesizedPCMTTS(chunk_delay_s=0.01)
    session = DuplexVoiceSession(llm=llm, tts=tts, min_clause_chars=20)

    cancel_latencies: list[float] = []
    total_post_cancel_leaks = 0

    for i in range(runs):
        state = {"cancelled": False, "leaks": 0}

        async def _sink(ev: StreamEvent, st: dict[str, int | bool] = state) -> None:
            if st["cancelled"] and ev.event_type in ("llm_token", "audio_chunk", "tts_clause"):
                st["leaks"] = int(st["leaks"]) + 1

        task = await session.start_turn(f"Barge-in run {i}", sink=_sink, mode="clause_stream")
        # Let tokens & first audio start flowing, then fire barge-in mid-stream
        await asyncio.sleep(0.08)
        state["cancelled"] = True
        cancel_ms = await session.barge_in(_sink)
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.03)
        cancel_latencies.append(cancel_ms)
        total_post_cancel_leaks += int(state["leaks"])

    return {
        "runs": runs,
        "cancel_p50_ms": round(float(np.percentile(cancel_latencies, 50)), 3),
        "cancel_p95_ms": round(float(np.percentile(cancel_latencies, 95)), 3),
        "max_cancel_ms": round(max(cancel_latencies), 3),
        "post_cancel_leaks": total_post_cancel_leaks,
    }


def benchmark_vad() -> dict:
    """Test 20ms frame VAD on silence, 2-frame noise spikes (must reject), and voiced speech."""
    vad = EnergyVAD(energy_threshold=0.02, start_frames=3, end_silence_frames=10)
    quiet = make_pcm_frame(0.002)
    loud = make_pcm_frame(0.25)

    # Sequence: 10 quiet -> 2-frame click (must NOT trigger) -> 10 quiet -> 15 speech -> 12 quiet
    frames = (
        [quiet] * 10
        + [loud] * 2
        + [quiet] * 10
        + [loud] * 15
        + [quiet] * 12
    )
    signals = [vad.process_frame(f) for f in frames]
    starts = [idx for idx, s in enumerate(signals) if s == "speech_start"]
    ends = [idx for idx, s in enumerate(signals) if s == "speech_end"]

    return {
        "total_frames": len(frames),
        "noise_spike_rejected": (len(starts) == 1 and starts[0] == 24),
        "speech_start_frame": starts[0] if starts else None,
        "speech_end_frame": ends[0] if ends else None,
        "hangover_frames_verified": (len(ends) == 1 and ends[0] == 46),
    }


async def run_all(mode: str, output_path: Path) -> dict:
    settings = get_settings()
    set_global_seed(settings.seed)
    llm: BaseStreamingLLM = (
        GeminiStreamingLLM(api_key=settings.gemini_api_key, model=settings.gemini_model)
        if mode == "gemini"
        else MockStreamingLLM(token_delay_s=0.015)
    )

    streaming = await benchmark_streaming_vs_buffered(llm)
    barge_in = await benchmark_barge_in(runs=10)
    vad = benchmark_vad()

    report = {
        "mode": mode,
        "model": settings.gemini_model if mode == "gemini" else "mock",
        "streaming_vs_buffered": streaming,
        "barge_in": barge_in,
        "vad": vad,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Voice Co-Pilot real-time benchmarks.")
    parser.add_argument("--mode", choices=["mock", "gemini"], default="mock")
    parser.add_argument("--output", type=Path, default=Path("artifacts/voice_benchmark.json"))
    args = parser.parse_args()
    report = asyncio.run(run_all(mode=args.mode, output_path=args.output))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
