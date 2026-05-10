# GipSTT API Guide for AI Agents

This guide is for AI agents and automation developers that need predictable API behavior and clear retry rules.

## 1. What This API Does

GipSTT exposes 4 HTTP endpoints for real-time STT session control over RTP:

- `POST /session/start`
- `POST /session/stop`
- `GET /health`
- `GET /sessions`

Important: there is no HTTP audio upload endpoint. Audio must be sent as UDP RTP to the allocated `rtp_port`.

## 2. Base URL

Read from `config.yaml`:

- `http.host`
- `http.port`

In this repository currently, `http.port = 18090`, so local base URL is usually:

```text
http://localhost:18090
```

## 3. Machine Contract (Short)

### 3.1 Start Session

- Method: `POST`
- Path: `/session/start`
- Body:

```json
{
  "call_id": "string",
  "speaker": "agent",
  "callback_url": "http://example.com/webhook",
  "sample_rate": 16000
}
```

Rules:
- `speaker` must be `"agent"` or `"caller"`
- `sample_rate` must be `8000` or `16000`
- `8000` input is upsampled internally to `16000`
- `callback_url` must be a valid `http` or `https` URL

Success `200`:

```json
{
  "call_id": "call-001",
  "speaker": "agent",
  "rtp_port": 40000,
  "status": "listening"
}
```

Common failures:
- `409`: session `(call_id, speaker)` already exists
- `503`: no port available or `rtp.max_sessions` reached
- `422`: request schema validation error

### 3.2 Stop Session

- Method: `POST`
- Path: `/session/stop`
- Body:

```json
{
  "call_id": "call-001",
  "speaker": "agent"
}
```

Success `200` (idempotent):

```json
{
  "call_id": "call-001",
  "speaker": "agent",
  "status": "stopped",
  "was_active": true
}
```

`was_active=false` means session was already absent, not an error.

### 3.3 Health

- Method: `GET`
- Path: `/health`

Success `200`:

```json
{
  "status": "ok",
  "active_sessions": 1,
  "ports_in_use": 1,
  "ports_available": 999,
  "model_loaded": true
}
```

### 3.4 List Sessions

- Method: `GET`
- Path: `/sessions`

Success `200`:

```json
{
  "sessions": [
    {
      "call_id": "call-001",
      "speaker": "agent",
      "rtp_port": 40000,
      "started_at": "2026-05-09T10:00:00.000000",
      "segments_sent": 3,
      "last_activity": "2026-05-09T10:00:20.000000"
    }
  ]
}
```

## 4. Callback Contract

When transcript segment is produced, server POSTs webhook:

- Header: `Content-Type: application/json`
- Optional header: `X-Signature` (hex HMAC-SHA256) if `callback.signing_secret` is configured

Payload:

```json
{
  "call_id": "call-001",
  "speaker": "agent",
  "text": "xin chao",
  "start_ms": 1200,
  "end_ms": 2500,
  "confidence": 0.0
}
```

Retry behavior:
- Retry on timeout/network error, HTTP `5xx`, `429`, `408`
- No retry on `2xx` or most `4xx`
- Backoff: `0.1s`, `0.2s`, `0.4s`, ...
- Retry count from `callback.retries`

## 5. Expected Agent Workflow

1. `GET /health` for preflight
2. `POST /session/start`
3. Stream RTP UDP to returned `rtp_port`
4. Receive transcript callbacks
5. `POST /session/stop` on call end

Pseudo-code:

```text
if health.status != "ok": wait and retry
start session
if 409: follow already-started path
if 503: exponential backoff and retry
stream RTP
collect callbacks
stop session (always)
```

## 6. RTP Input Notes (Implementation Oriented)

- RTP version must be `2`
- RTP extension header (`X=1`) is not supported
- Payload is parsed directly as `int16`, then normalized to `[-1, 1]`
- Internal VAD and inference pipeline is `16kHz` mono
- If source audio is `8000`, each RTP chunk is resampled before buffering

## 7. OpenAPI Discovery

FastAPI default routes are available:

- Swagger UI: `/docs`
- OpenAPI JSON: `/openapi.json`

Agent can read `/openapi.json` at runtime to generate client behavior dynamically.

## 8. Known Limitations in Current Codebase (as of 2026-05-09)

These are direct code-based observations:

1. `callback_url` from `POST /session/start` is accepted, but callback send path currently uses fixed URL from `CallbackClient` instance.
2. Inference engine calls `stream.input_finished()`, but `sherpa_onnx==1.13.0` `OfflineStream` does not expose this method.

For production agent integration, patch both items first.

## 9. Error Handling Policy for Agents

- `200`: success
- `409` on start: handle as idempotency/conflict path
- `422`: caller bug, fix payload before retry
- `503`: retry with backoff and jitter

Suggested retry template:

```text
max_attempts = 5
base_delay = 0.25s
delay = base_delay * (2 ** attempt) + random_jitter
```

## 10. Minimal cURL Smoke Test

```bash
# 1) health
curl http://localhost:18090/health

# 2) start
curl -X POST http://localhost:18090/session/start \
  -H "Content-Type: application/json" \
  -d '{
    "call_id":"smoke-001",
    "speaker":"agent",
    "callback_url":"http://localhost:9000/webhook",
    "sample_rate":8000
  }'

# 3) stop
curl -X POST http://localhost:18090/session/stop \
  -H "Content-Type: application/json" \
  -d '{
    "call_id":"smoke-001",
    "speaker":"agent"
  }'
```

## 11. Source of Truth

If docs and behavior conflict, trust code:

- `src/gipstt/api/routes.py`
- `src/gipstt/api/schemas.py`
- `src/gipstt/session/manager.py`
- `src/gipstt/session/rtp_session.py`
- `src/gipstt/callback/client.py`
