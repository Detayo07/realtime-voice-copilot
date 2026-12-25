from __future__ import annotations

import base64
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from voice_copilot.audio import SynthesizedPCMTTS
from voice_copilot.config import get_settings, set_global_seed
from voice_copilot.llm import build_streaming_llm
from voice_copilot.pipeline import DuplexVoiceSession
from voice_copilot.schemas import StreamEvent
from voice_copilot.vad import EnergyVAD

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"

app = FastAPI(title="Real-Time Streaming Voice Co-Pilot", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def demo_page() -> HTMLResponse:
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.websocket("/ws/voice")
async def voice_websocket(ws: WebSocket) -> None:
    await ws.accept()
    settings = get_settings()
    set_global_seed(settings.seed)

    vad = EnergyVAD(
        energy_threshold=settings.vad_energy_threshold,
        start_frames=settings.vad_start_frames,
        end_silence_frames=settings.vad_end_silence_frames,
    )
    session = DuplexVoiceSession(
        llm=build_streaming_llm(settings),
        tts=SynthesizedPCMTTS(sample_rate=settings.sample_rate, frame_ms=settings.frame_ms),
        min_clause_chars=settings.min_clause_chars,
        telemetry_path=settings.telemetry_log_path,
    )

    async def send_event(event: StreamEvent) -> None:
        await ws.send_text(event.model_dump_json())

    try:
        while True:
            msg = await ws.receive_json()
            msg_type = msg.get("type")

            if msg_type == "barge_in":
                await session.barge_in(send_event)
            elif msg_type == "audio_frame":
                pcm_bytes = base64.b64decode(msg.get("pcm_b64", ""))
                sig = vad.process_frame(pcm_bytes)
                if sig == "speech_start" and session.is_responding:
                    await session.barge_in(send_event)
                if sig in ("speech_start", "speech_end"):
                    await send_event(
                        StreamEvent(event_type="vad_event", turn_id=session._active_turn_id, text=sig)
                    )
            elif msg_type == "user_turn":
                text = str(msg.get("text", "")).strip()
                mode = msg.get("mode", "clause_stream")
                if text:
                    await session.start_turn(user_text=text, sink=send_event, mode=mode)
    except WebSocketDisconnect:
        if session.is_responding:
            await session.barge_in(send_event)
