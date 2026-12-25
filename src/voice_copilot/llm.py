from __future__ import annotations

import asyncio
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from voice_copilot.config import Settings

COPILOT_SYSTEM_PROMPT = (
    "You are a concise real-time voice co-pilot for software engineers. "
    "Respond in 2 to 4 short, clear spoken sentences without markdown formatting or bullet points."
)


class BaseStreamingLLM(ABC):
    @abstractmethod
    async def stream(self, prompt: str) -> AsyncIterator[str]:
        """Yield text delta tokens asynchronously."""
        yield ""  # pragma: no cover


class GeminiStreamingLLM(BaseStreamingLLM):
    """Async token streamer wrapping google-genai generate_content_stream."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is empty. Set it in .env or use LLM_PROVIDER=mock.")
        from google import genai
        from google.genai import types

        self._client = genai.Client(api_key=api_key)
        self._types = types
        self.model = model

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None | Exception] = asyncio.Queue()
        stop_flag = threading.Event()

        def _producer() -> None:
            try:
                stream = self._client.models.generate_content_stream(
                    model=self.model,
                    contents=prompt,
                    config=self._types.GenerateContentConfig(
                        system_instruction=COPILOT_SYSTEM_PROMPT,
                        temperature=0.2,
                    ),
                )
                for chunk in stream:
                    if stop_flag.is_set():
                        break
                    text = getattr(chunk, "text", None)
                    if text:
                        loop.call_soon_threadsafe(queue.put_nowait, text)
            except Exception as exc:  # noqa: BLE001
                if not stop_flag.is_set():
                    loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            stop_flag.set()


class MockStreamingLLM(BaseStreamingLLM):
    """Deterministic token streamer for offline unit tests and barge-in stress tests."""

    def __init__(self, token_delay_s: float = 0.015) -> None:
        self.token_delay_s = token_delay_s

    async def stream(self, prompt: str) -> AsyncIterator[str]:
        reply = (
            "First, check whether your WebSocket handler cancels in-flight tasks on barge-in. "
            "Second, flush speakable clauses at punctuation boundaries to cut first-audio latency. "
            "Finally, log stage-by-stage timestamps so you can measure every millisecond."
        )
        for word in reply.split(" "):
            await asyncio.sleep(self.token_delay_s)
            yield word + " "


def build_streaming_llm(settings: Settings) -> BaseStreamingLLM:
    if settings.llm_provider == "mock" or not settings.gemini_api_key:
        return MockStreamingLLM()
    return GeminiStreamingLLM(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
