# GipSTT Server Design Specification

**Date:** 2026-05-06 (revised 2026-05-07)
**Status:** Draft
**Author:** Claude (via brainstorming skill)
**Python:** 3.11+ (asyncio.TaskGroup, datagram protocol stability)

## Overview

GipSTT is a real-time Speech-to-Text server that receives RTP audio streams from Asterisk PBX, transcribes Vietnamese speech using Gipformer, and delivers transcripts via HTTP webhooks.

**Core requirements:**
- Receive UDP RTP audio (slin16, 16kHz mono) from Asterisk
- Transcribe Vietnamese speech using Gipformer ONNX model
- Detect speech segments via Silero VAD
- Send transcripts to PBX via HTTP webhook callbacks
- Support 10+ concurrent call sessions
- Latency < 1.5s from silence detection to callback

## Architecture

### System Diagram

```
PBX (Asterisk)
    │  POST /session/start|stop  (HTTP :8090)
    │  RTP UDP packets           (UDP :40000-41000)
    ▼
┌─────────────────────────────────────────────────────┐
│                    STT Server                        │
│                                                      │
│  FastAPI (uvicorn)                                   │
│  ├── POST /session/start  → PortPool.allocate()     │
│  ├── POST /session/stop   → SessionManager.stop()   │
│  └── GET  /health                                    │
│                                                      │
│  SessionManager                                      │
│  └── sessions: Dict[call_id+speaker → RTPSession]   │
│                                                      │
│  RTPSession (per call_id+speaker)                   │
│  ├── asyncio.DatagramProtocol (UDP listener)        │
│  ├── AudioBuffer (raw PCM int16 → float32)          │
│  ├── SileroVAD (chunk-by-chunk, detects silence)    │
│  ├── GipformerInference (run_in_executor)           │
│  └── CallbackClient (async httpx, retry 1x)         │
│                                                      │
│  PortPool (40000–41000, thread-safe)                │
│  ThreadPoolExecutor (Gipformer blocking inference)  │
└─────────────────────────────────────────────────────┘
    │  POST {callback_url}  (HTTP webhook)
    ▼
PBX Webhook (:8767)
```

### Component Responsibilities

**1. PortPool**
- Manages UDP port allocation from configurable range (default 40000–41000)
- Thread-safe set operations for allocate/release
- Returns 503 when pool exhausted

**2. RTPSession**
- One instance per `(call_id, speaker)` tuple
- Owns UDP socket via `asyncio.DatagramProtocol`
- Maintains AudioBuffer for incoming PCM chunks
- Runs VAD on each chunk to detect speech/silence boundaries
- Submits audio segments to GipformerEngine via ThreadPoolExecutor
- Sends transcripts via CallbackClient

**3. SessionManager**
- Dictionary mapping `(call_id, speaker)` → RTPSession
- Handles session lifecycle (create, stop, cleanup)
- Enforces max concurrent session limit
- All session state mutations happen on the FastAPI event loop (created by uvicorn). Session creation calls `loop.create_datagram_endpoint(...)` directly from the route handler, so the protocol's `datagram_received` callback runs on the same loop.

**Session invariants:**
- One UDP port → exactly one `RTPSession` → exactly one `(call_id, speaker)`. Ports are never shared.
- Per-session inference is **serialized**: only one in-flight inference task per session at a time. Subsequent silence events while inference is running queue behind a per-session `asyncio.Lock`. This guarantees callbacks arrive in temporal order without an explicit sequence number.
- The Lock is held only during `await loop.run_in_executor(...)` and the subsequent `await callback_client.send(...)`; the RTP protocol callback never blocks on it.

**4. GipformerEngine**
- Singleton that loads Gipformer ONNX model files (encoder/decoder/joiner + tokens.txt) once at startup
- Exposes `transcribe(audio: np.ndarray) -> TranscriptResult` returning `(text, confidence, duration_ms)`
- Maintains a **pool of `sherpa_onnx.OfflineRecognizer` instances** (size = `inference.thread_pool_size`), checked out per call.
  - `OfflineRecognizer.create_stream()` is single-use; recognizer instances themselves are not documented as thread-safe, so each worker thread gets its own dedicated instance from the pool (avoids both global lock contention and undefined races).
  - Implementation: `queue.Queue` of recognizer instances; `transcribe()` does `recognizer = pool.get(); try: ...; finally: pool.put(recognizer)`.
- Runs synchronously inside `ThreadPoolExecutor` workers; the executor's `max_workers` MUST equal the recognizer pool size.

**Cross-thread coordination (critical):**
- `loop.run_in_executor(executor, engine.transcribe, audio)` returns an `asyncio.Future` that resolves on the event loop — this is the only correct pattern. Do **not** use raw `concurrent.futures.Future.add_done_callback`, since the callback would run in the worker thread and accessing `httpx.AsyncClient` from there is unsafe.
- Pattern:
  ```python
  result = await loop.run_in_executor(executor, engine.transcribe, audio)
  await callback_client.send(result)  # back on event loop
  ```
- Each segment is processed by an `asyncio.Task` spawned per silence-detected event so subsequent RTP packets keep buffering on the protocol callback while inference runs.

**5. CallbackClient**
- Async HTTP client using httpx
- Retries once on timeout (>2s)
- Does not block inference pipeline

## Data Flow

### RTP Processing Loop

**Sample-rate constants:**
- RTP packet: 20ms @ 16kHz mono = **320 samples** (640 bytes slin16)
- Silero VAD frame: **512 samples** (32ms) — fixed by Silero v4/v5; non-negotiable
- These do not align: 320 ≠ 512. The session keeps a small **VAD residue buffer** (`np.float32` ring) that accumulates incoming RTP samples and emits 512-sample windows whenever enough audio is queued.

```python
# asyncio.DatagramProtocol.datagram_received callback
1. UDP packet arrives (~172 bytes header+payload; 320 samples slin16 = 640 bytes payload)
2. Parse RTP header (skip 12 bytes + CSRC if present), extract payload
3. Convert PCM int16 → float32 normalized [-1, 1]
4. Append to AudioBuffer (rolling segment buffer) AND to vad_residue
5. While len(vad_residue) >= 512:
     window = vad_residue[:512]; vad_residue = vad_residue[512:]
     speech_prob = silero_vad(window)  # one VAD call per 512-sample window
     update_vad_state(speech_prob)

# VAD state machine (frame = 512 samples = 32ms)
- speech_prob > speech_prob_threshold → state = SPEAKING (reset silence_frames)
- speech_prob ≤ speech_prob_threshold AND state == SPEAKING → silence_frames += 1
- silence_frames * 32ms ≥ silence_threshold_ms (default 500ms → 16 frames) → SILENCE_DETECTED
- speech_prob ≤ threshold AND state == IDLE → discard window from segment buffer (don't accumulate pure silence)

# On SILENCE_DETECTED:
6. Snapshot AudioBuffer → contiguous float32 array (trim trailing silence frames)
7. If snapshot duration < min_segment_ms (default 200ms): skip (likely noise/glitch)
8. Spawn asyncio.Task: process_segment(snapshot, start_ms, end_ms)
9. Clear AudioBuffer, set state = IDLE, silence_frames = 0
10. Protocol callback returns immediately; next datagram resumes the loop

# process_segment (per-session async task, serialized via asyncio.Lock):
11. async with session.inference_lock:
12.   result = await loop.run_in_executor(executor, engine.transcribe, audio)
13.   if result.text and (no confidence available OR result.confidence ≥ min_confidence):
14.     await callback_client.send(call_id, speaker, result, start_ms, end_ms)
15. (Lock released; next queued segment proceeds in temporal order)
```

**Key design decisions:**
- VAD operates on fixed 512-sample windows decoupled from RTP packet size via a residue buffer.
- Default silence threshold = 500ms ≈ 16 VAD frames (computed: `ceil(silence_threshold_ms / 32)`).
- Inference is offloaded to the executor; the protocol callback never blocks. Per-session `asyncio.Lock` serializes inference + callback so transcripts arrive in temporal order without explicit sequencing.
- If the user keeps speaking past `max_buffer_seconds` without a silence boundary, the session force-flushes (submits current buffer for inference, resets state) to bound memory.

### Session Lifecycle

**Start:**
1. PBX calls `POST /session/start` with `call_id`, `speaker`, `callback_url`
2. SessionManager checks if `(call_id, speaker)` already exists → 409 if yes
3. PortPool allocates UDP port → 503 if exhausted
4. Create RTPSession, bind UDP socket, start listening
5. Return `{"rtp_port": 40012, "status": "listening"}`
6. PBX configures Asterisk to stream RTP to this port

**Stop (idempotent):**
1. PBX calls `POST /session/stop` with `call_id`, `speaker`
2. SessionManager looks up `(call_id, speaker)`:
   - Not found → return `{status: "stopped", was_active: false}` immediately
   - Found → continue
3. Mark session as stopping (rejects further RTP packets — protocol callback short-circuits)
4. If AudioBuffer has > min_segment_ms of audio → spawn background flush task (final inference + callback, bounded by 3s timeout)
5. Close UDP socket, release port via PortPool, remove from session map
6. Return `{status: "stopped", was_active: true}` immediately (flush completes in background; failures logged but do not affect response)

## API Contracts

### POST /session/start

**Request:**
```json
{
  "call_id": "abc123",
  "speaker": "agent",
  "callback_url": "http://pbx:8767/transcript",
  "sample_rate": 16000
}
```

**Field constraints (pydantic-validated):**
- `call_id`: non-empty string, max 128 chars, ASCII-printable.
- `speaker`: enum `"agent" | "caller"` (extensible via config if needed later).
- `callback_url`: must be a valid `http://` or `https://` URL.
- `sample_rate`: literal `16000` (only supported rate). Other values → 422.

**Response 200:**
```json
{
  "call_id": "abc123",
  "speaker": "agent",
  "rtp_port": 40012,
  "status": "listening"
}
```

**Errors:**
- 409 Conflict: session already exists for `(call_id, speaker)`
- 503 Service Unavailable: port pool exhausted OR max concurrent sessions reached
- 422 Unprocessable Entity: validation error (bad sample_rate, invalid URL, etc.)
- 401 Unauthorized: missing/invalid bearer token (if auth enabled)

### POST /session/stop

**Request:**
```json
{
  "call_id": "abc123",
  "speaker": "agent"
}
```

**Response 200 (idempotent):**
```json
{
  "call_id": "abc123",
  "speaker": "agent",
  "status": "stopped",
  "was_active": true
}
```

- `was_active: true` if a session existed and was just stopped
- `was_active: false` if no session existed (already stopped, or never started). Still returns 200 — operation is idempotent so PBX retries on timeout don't error.

**Errors:**
- 401 Unauthorized: missing/invalid bearer token (if auth enabled)
- 422 Unprocessable Entity: validation error (missing fields)
- (No 404 — calling stop on an unknown session is not an error.)

### GET /health

**Response 200:**
```json
{
  "status": "ok",
  "active_sessions": 3,
  "ports_in_use": 3,
  "ports_available": 998,
  "model_loaded": true
}
```

### GET /sessions

**Response 200:**
```json
{
  "sessions": [
    {
      "call_id": "abc123",
      "speaker": "agent",
      "rtp_port": 40012,
      "started_at": "2026-05-07T14:32:10Z",
      "segments_sent": 5,
      "last_activity": "2026-05-07T14:33:42Z"
    }
  ]
}
```

**Purpose:** Debugging and monitoring. Lists all active sessions with basic stats. Not intended for high-frequency polling (no pagination in MVP).

### Webhook Callback (STT → PBX)

**POST {callback_url}:**
```json
{
  "call_id": "abc123",
  "speaker": "agent",
  "text": "tôi muốn nâng gói cước",
  "start_ms": 12400,
  "end_ms": 14800,
  "confidence": null
}
```

- `start_ms` / `end_ms`: milliseconds elapsed since `/session/start` returned 200 (server-side `time.monotonic()` at session creation = t=0). This is independent of RTP timestamps and PBX clock skew.
- `confidence`: `null` in MVP (recognizer does not expose scores); reserved for future numeric `0.0–1.0` value.
- Optional header `X-Gipstt-Signature: sha256=<hex>` when `callback.signing_secret` is configured.

**Trigger rules:**
- Send after VAD detects silence ≥ `silence_threshold_ms` (default 500ms)
- Skip if `text` is empty (whitespace-only also counts as empty)
- Skip if `confidence` is non-null and below `inference.min_confidence` (ignored when confidence is null — see "Confidence unavailable" below)
- `confidence` field is `null` when the recognizer does not expose a score (current MVP)
- Retry policy: see "Callback Failures"
- Do not block the inference pipeline (callback runs in its own task per segment, serialized only with that session's previous segment)

## Error Handling & Edge Cases

### RTP Edge Cases

**Packet ordering:**
- Use RTP sequence number to reorder packets
- Drop packets if gap > 1s (assume network issue)

**Packet loss:**
- Log warning if loss > 30% over 5s window
- Continue processing (VAD + inference handle gaps gracefully)

**Timing:**
- Packets arriving before `/session/start` completes → impossible (port not allocated yet)
- Packets arriving after `/session/stop` → dropped (socket closed)

### Inference Failures

**Gipformer exception:**
- Log error with call_id, speaker, audio length
- Drop segment, continue session (do not kill session)

**Confidence unavailable:**
- `sherpa_onnx.OfflineRecognizer` for RNNT models does not expose per-utterance confidence scores in the current API (as of 2026-05).
- **Do not use text-length heuristics** (`len(text) / 5`) — Vietnamese has many valid short utterances ("vâng", "dạ", "ừ", "không") that would be incorrectly filtered.
- **MVP approach**: Return all non-empty transcripts; set `confidence: null` in webhook payload. Let the PBX/application layer decide filtering based on domain logic (e.g., ignore single-character results if needed).
- **Post-MVP**: If acoustic confidence becomes critical, options include:
  1. Compute frame-level log-probs from ONNX outputs (requires custom post-processing)
  2. Switch to a model/framework that exposes confidence natively
  3. Train a separate confidence estimator on (audio, transcript) pairs
- Config: `inference.min_confidence` is ignored when `confidence == null`; only applies if a future implementation provides real scores.

### Callback Failures

**Retry policy** (configurable via `callback.retries`, default 1):
| Outcome                         | Action            |
|---------------------------------|-------------------|
| Timeout (> `callback.timeout_seconds`) | Retry            |
| `httpx.ConnectError`            | Retry            |
| HTTP 5xx                         | Retry            |
| HTTP 408, 429                    | Retry            |
| HTTP 4xx (other)                 | Do not retry — log + drop |
| HTTP 2xx, 3xx                    | Success — done   |

- After retries exhausted → log error with `call_id, speaker, segment_start_ms, error`, drop segment.
- Retries use the same payload; backoff is fixed at `min(timeout_seconds, 1s)` between attempts.
- Outgoing webhook auth: if PBX requires it, the STT server signs requests with HMAC-SHA256 using `callback.signing_secret` (config). Header: `X-Gipstt-Signature: sha256=<hex>`. Disabled when secret is unset (MVP default — relies on network isolation).

### Resource Limits

**Max concurrent sessions:**
- Default 10 (configurable)
- `/session/start` returns 503 when limit reached

**AudioBuffer max duration:**
- 30 seconds (prevents memory leak if VAD never triggers)
- Force flush + reset if exceeded

**Thread pool size:**
- 4 threads (sufficient for 10 sessions with bursty inference)

## Configuration

**config.yaml:**
```yaml
http:
  host: "0.0.0.0"
  port: 8090
  auth_token: null  # optional bearer token for incoming requests

rtp:
  port_range: [40000, 41000]
  max_sessions: 10

vad:
  silence_threshold_ms: 500       # → 16 frames @ 32ms
  speech_prob_threshold: 0.5
  min_segment_ms: 200             # drop segments shorter than this (likely noise)

inference:
  thread_pool_size: 4              # = recognizer pool size
  max_buffer_seconds: 30           # force-flush if no silence detected
  min_confidence: 0.6              # ignored when recognizer returns null

callback:
  timeout_seconds: 2
  retries: 1
  signing_secret: null             # optional HMAC-SHA256 secret for outgoing webhooks

model:
  hf_repo: "g-group-ai-lab/gipformer-65M-rnnt"
  cache_dir: "./models"
  num_threads: 1                   # per-recognizer ONNX intra-op threads (keep low; parallelism comes from pool)

logging:
  level: "INFO"
  file: "./logs/stt.log"
  rotation:
    max_bytes: 10485760            # 10 MB
    backup_count: 5
  format: "json"                   # json | text
```

**Config loading:**
- `config.yaml` is loaded at startup and merged into a `pydantic.BaseSettings` model.
- Since `pydantic-settings` does not natively support YAML, we implement a custom settings source via `BaseSettings.model_config["customise_sources"]` (or use the small `pydantic-settings-yaml` package — pinned in deps).
- Environment variable overrides use double-underscore for nesting: `GIPSTT_HTTP__PORT=9000` overrides `http.port`.
- Validation failures at startup → server exits with non-zero code and logs the offending field.

**Environment variable overrides:**
- `GIPSTT_HTTP__PORT=9000` → overrides `http.port`
- `GIPSTT_RTP__PORT_RANGE=[50000,51000]` → overrides `rtp.port_range`

## Project Structure

```
GipSTT/
├── src/gipstt/
│   ├── __init__.py
│   ├── main.py              # FastAPI app entrypoint
│   ├── config.py            # pydantic Settings load
│   ├── api/
│   │   ├── routes.py        # /session/start, /stop, /health
│   │   └── schemas.py       # pydantic request/response
│   ├── session/
│   │   ├── manager.py       # SessionManager
│   │   ├── rtp_session.py   # RTPSession + DatagramProtocol
│   │   ├── port_pool.py     # PortPool
│   │   └── audio_buffer.py  # AudioBuffer
│   ├── inference/
│   │   ├── engine.py        # GipformerEngine singleton
│   │   └── vad.py           # SileroVAD wrapper
│   ├── callback/
│   │   └── client.py        # CallbackClient (httpx)
│   └── utils/
│       ├── rtp.py           # RTP header parse
│       └── logging.py
├── tests/
│   ├── unit/
│   │   ├── test_port_pool.py
│   │   ├── test_audio_buffer.py
│   │   ├── test_rtp_parser.py
│   │   └── test_vad.py
│   ├── integration/
│   │   ├── test_session_lifecycle.py
│   │   └── test_callback_retry.py
│   └── fixtures/
│       └── sample_vi.wav
├── config.yaml
├── pyproject.toml
├── README.md
└── docs/superpowers/specs/
```

## Testing Strategy

### Unit Tests
- **PortPool:** allocate/release, thread safety, exhaustion
- **AudioBuffer:** append, concatenate, clear
- **RTP parser:** header extraction, payload validation
- **VAD state machine:** speech/silence transitions (mock Silero)

### Integration Tests
- **Session lifecycle:** `/session/start` → send RTP packets → verify callback → `/session/stop` → port released
- **Callback retry:** mock httpx server returns timeout → verify 1 retry
- **Concurrency:** spawn 10 sessions in parallel, no port collision
- **Real audio:** use `sample_vi.wav` → verify expected transcript (requires real model)

### CI/CD Considerations
- Unit tests run without model (mock GipformerEngine)
- Integration tests gated behind `--with-model` flag (load real model locally)
- Model download (~280MB) cached in CI

## Dependencies

**Core:**
- `fastapi >= 0.110` — HTTP API framework
- `uvicorn[standard] >= 0.29` — ASGI server
- `sherpa-onnx >= 1.10` — Gipformer inference (provides `OfflineRecognizer` for RNNT)
- **Silero VAD**: load via `torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)` with on-disk cache. Pin via the `silero-vad` PyPI package (official wrapper, ≥ 5.0) to avoid ad-hoc unofficial forks.
- `httpx >= 0.27` — async HTTP client for callbacks
- `pydantic >= 2.5`, `pydantic-settings >= 2.2` — config + validation
- `pydantic-settings-yaml` (or custom YAML source) — YAML config loading
- `numpy` — audio array processing
- `pyyaml` — config file parsing
- `huggingface-hub` — model download from `hf_repo`

**Dev:**
- `pytest`, `pytest-asyncio` — testing
- `pytest-httpx` — mock httpx in callback tests
- `black`, `ruff` — formatting + linting

**Python:** 3.11+ required.

## Performance Targets

- **Latency:** < 1.5s from silence detection to callback sent (P95)
- **Throughput:** 10+ concurrent sessions without degradation on target hardware
- **Memory:** Model loaded once (singleton), AudioBuffer capped at 30s float32 mono = ~1.9MB per session
- **Inference:** RTF < 0.3 expected based on Gipformer ONNX benchmarks; verify on deployment hardware during integration testing

## Security Considerations

**Optional bearer token auth:**
- If `http.auth_token` set in config → require `Authorization: Bearer <token>` header
- Return 401 if missing/invalid

**Network isolation:**
- Bind HTTP server to `0.0.0.0` (configurable)
- UDP port range should be firewalled to allow only PBX IP

**Input validation:**
- Pydantic schemas validate all HTTP inputs
- RTP packets validated for header structure (drop malformed)

## Future Enhancements (Out of Scope)

- Streaming inference (requires Gipformer streaming support)
- Multi-language support (requires language detection or config)
- Diarization (speaker identification within single stream)
- Metrics export (Prometheus endpoint)
- TLS/DTLS for RTP encryption

## Open Questions

Resolved during 2026-05-07 revision:
- ✅ Thread-safety of `OfflineRecognizer`: handled via per-thread recognizer pool, not shared instance.
- ✅ Cross-thread callback: `loop.run_in_executor` returns asyncio.Future; no `add_done_callback` from worker thread.
- ✅ VAD chunk math: residue buffer emits 512-sample windows; silence threshold computed as `ceil(ms/32)` frames.
- ✅ Confidence: not exposed by recognizer in MVP; webhook sends `null` and lets app layer decide.
- ✅ `/session/stop` idempotency: always 200 with `was_active` flag.
- ✅ Silero VAD source: official PyPI wrapper + torch.hub cache.

Remaining items deferred to integration testing:
- Verify Gipformer model card on HuggingFace exposes sherpa-onnx-compatible artifacts (encoder.onnx, decoder.onnx, joiner.onnx, tokens.txt). If repo layout differs, add a download/conversion step.
- Measure actual RTF on target hardware to confirm 4-thread pool is sufficient for 10 concurrent sessions.

## Approval

**Status:** Revised 2026-05-07 — ready for implementation planning.
