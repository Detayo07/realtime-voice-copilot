# Real-Time Streaming Voice Co-Pilot

A greenfield full-duplex streaming voice pipeline (**20ms frame VAD → streaming `gemini-3.5-flash-lite` → clause-level sentence chunker → chunked PCM TTS over WebSockets**) focused on **sub-second Time-to-First-Audio (TTFB)**, **instant asyncio barge-in cancellation**, and **stage-by-stage latency telemetry**.

## Architecture

```mermaid
flowchart LR
    MIC[Audio Frames / Text over WS] --> VAD["20ms Frame Energy VAD\n(start=3, hangover=12)"]
    VAD -->|speech_start while speaking| BI["Epoch-Gated Barge-In\n(cancel LLM + TTS tasks)"]
    VAD -->|user_turn| LLM["Streaming LLM\n(gemini-3.5-flash-lite)"]
    LLM -->|token deltas| CH["ClauseChunker\n(flush at punctuation >= 24 chars)"]
    CH -->|speakable clause| TTS["Chunked PCM-16 TTS\n(20ms frames)"]
    TTS -->|WebSocket duplex| OUT["Live Client + Stage TTFB Telemetry"]
```

## Quickstart

```bash
cp .env.example .env
# Add GEMINI_API_KEY in .env (unit tests and mock benchmarks run fully offline)

make setup
make test
make eval
make eval-live
make serve
# Open http://localhost:8004 for the live WebSocket duplex demo
```

## Benchmark Results

### 1. Buffered vs. Clause-Streamed TTFB (`gemini-3.5-flash-lite`, 5 prompts, `SEED=42`)

| Mode | LLM TTFT p50 | First-Audio TTFB p50 | First-Audio TTFB p95 | Total Turn p50 |
| :--- | :---: | :---: | :---: | :---: |
| `buffered` | `522.5 ms` | `809.4 ms` | `2,357.5 ms` | `910.5 ms` |
| **`clause_stream`** | `641.3 ms` | **`680.3 ms` (-16.0%)** | **`1,670.6 ms` (-29.1%)** | `913.0 ms` |

- Clause-level flushing cut median Time-to-First-Audio by **129.1 ms** (`809.4 → 680.3 ms`) and tail `p95` Time-to-First-Audio by **686.9 ms** (`2,357.5 → 1,670.6 ms`) with negligible change in total turn duration.

### 2. Barge-In Interruption Stress Test (10 mid-stream interrupts)

- **Cancel latency:** `p50 = 0.141 ms` · `p95 = 0.302 ms` · `max = 0.390 ms`
- **Post-cancel leaked chunks/tokens:** **`0`** (epoch-gated sink + `asyncio.Task.cancel()`)

### 3. Frame-Level Energy VAD (20ms PCM-16 frames)

- 2-frame loud click/noise spike rejected (`start_frames=3`): **PASS**
- Hangover silence detection (`end_silence_frames=10`): **PASS** (`speech_start=frame 24`, `speech_end=frame 46`)

## Failure Analysis

1. **Early-comma stall bug in `ClauseChunker` (caught by `pytest`):**
   - *What broke:* Using `re.search()` on the buffer always re-matched the first short comma (e.g. `"Hello world, "`, `< 24` chars) and broke out of the loop—preventing later sentence boundaries (`.`, `?`, `!`) from flushing until `flush()` at stream end, silently degrading `clause_stream` back into buffered playback!
   - *Fix:* Switched to `re.finditer()` so short early commas are skipped and the first qualifying boundary flushes immediately.
2. **Thread-to-asyncio cancellation on live Gemini streaming:**
   - *Risk:* `google-genai`'s `generate_content_stream` is synchronous; cancelling the outer `asyncio.Task` alone leaves the background thread reading tokens until stream end.
   - *Fix:* Paired `asyncio.Task.cancel()` with a `threading.Event` `stop_flag` checked on every streamed chunk plus an epoch-gated `_emit_if_current` sink so stale tokens never reach the WebSocket after barge-in.
