# GipSTT API Documentation

Complete API reference for the GipSTT real-time transcription server.

If you are building automation/AI agents, read [API_AGENT_GUIDE.md](API_AGENT_GUIDE.md) first for machine-oriented usage patterns and retry behavior.

## Base URL

```
http://localhost:8090
```

Replace `localhost:8090` with your server's address and port (configured in `config.yaml`).

## Authentication

Currently, the API does not require authentication. For production deployments, consider:
- Placing the server behind a reverse proxy with authentication
- Using network-level security (VPN, firewall rules)
- Implementing API key authentication in a custom middleware

## Content Type

All requests and responses use `application/json` unless otherwise specified.

---

## Endpoints

### 1. Start Transcription Session

Start a new real-time transcription session. Allocates a UDP port for receiving RTP audio.

**Endpoint**: `POST /session/start`

**Request Body**:

```json
{
  "call_id": "string",
  "speaker": "agent" | "caller",
  "callback_url": "http://example.com/webhook",
  "sample_rate": 16000
}
```

**Fields**:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `call_id` | string | Yes | Unique identifier for the call. Used to correlate sessions. |
| `speaker` | string | Yes | Speaker type. Must be `"agent"` or `"caller"`. |
| `callback_url` | string (URL) | Yes | HTTP endpoint to receive transcription results. Must be a valid HTTP/HTTPS URL. |
| `sample_rate` | integer | Yes | Audio sample rate in Hz. Supported values: `8000` or `16000`. `8000` is upsampled internally to `16000`. |

**Response**: `200 OK`

```json
{
  "call_id": "call-123",
  "speaker": "caller",
  "rtp_port": 40001,
  "status": "listening"
}
```

**Response Fields**:

| Field | Type | Description |
|-------|------|-------------|
| `call_id` | string | Echo of the request call_id |
| `speaker` | string | Echo of the request speaker |
| `rtp_port` | integer | Allocated UDP port for RTP audio (1024-65535) |
| `status` | string | Session status, always `"listening"` on success |

**Error Responses**:

- `409 Conflict`: Session already exists for this call_id + speaker combination
  ```json
  {
    "detail": "Session already exists: call-123 caller"
  }
  ```

- `503 Service Unavailable`: No available ports or max sessions reached
  ```json
  {
    "detail": "Port pool exhausted"
  }
  ```
  or
  ```json
  {
    "detail": "Maximum sessions reached: 10"
  }
  ```

- `422 Unprocessable Entity`: Invalid request body (validation error)
  ```json
  {
    "detail": [
      {
        "loc": ["body", "sample_rate"],
        "msg": "Input should be 8000 or 16000",
        "type": "literal_error"
      }
    ]
  }
  ```

**Example**:

```bash
curl -X POST http://localhost:8090/session/start \
  -H "Content-Type: application/json" \
  -d '{
    "call_id": "call-123",
    "speaker": "caller",
    "callback_url": "http://pbx.example.com/webhook",
    "sample_rate": 8000
  }'
```

**Notes**:
- Each call can have two sessions: one for "agent" and one for "caller"
- The allocated RTP port is where you should send audio packets
- Audio may be 8kHz telephony or slin16 format: 16kHz, mono, 16-bit PCM, RTP payload type 10
- Set `sample_rate=8000` for telephony input; GipSTT upsamples to 16kHz internally
- Sessions automatically clean up after inactivity or when stopped

---

### 2. Stop Transcription Session

Stop an active transcription session and release the allocated port.

**Endpoint**: `POST /session/stop`

**Request Body**:

```json
{
  "call_id": "string",
  "speaker": "agent" | "caller"
}
```

**Fields**:

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `call_id` | string | Yes | Call identifier from session start |
| `speaker` | string | Yes | Speaker type: `"agent"` or `"caller"` |

**Response**: `200 OK`

```json
{
  "call_id": "call-123",
  "speaker": "caller",
  "status": "stopped",
  "was_active": true
}
```

**Response Fields**:

| Field | Type | Description |
|-------|------|-------------|
| `call_id` | string | Echo of the request call_id |
| `speaker` | string | Echo of the request speaker |
| `status` | string | Always `"stopped"` |
| `was_active` | boolean | `true` if session existed and was stopped, `false` if session didn't exist |

**Error Responses**:

- `422 Unprocessable Entity`: Invalid request body

**Example**:

```bash
curl -X POST http://localhost:8090/session/stop \
  -H "Content-Type: application/json" \
  -d '{
    "call_id": "call-123",
    "speaker": "caller"
  }'
```

**Notes**:
- This endpoint is idempotent: calling it multiple times has the same effect
- Returns `200 OK` even if the session doesn't exist (`was_active: false`)
- Always call this when a call ends to free resources

---

### 3. Health Check

Check server health and resource availability.

**Endpoint**: `GET /health`

**Request**: No body required

**Response**: `200 OK`

```json
{
  "status": "ok",
  "active_sessions": 2,
  "ports_in_use": 2,
  "ports_available": 998,
  "model_loaded": true
}
```

**Response Fields**:

| Field | Type | Description |
|-------|------|-------------|
| `status` | string | Overall health status, always `"ok"` if server is running |
| `active_sessions` | integer | Number of currently active transcription sessions |
| `ports_in_use` | integer | Number of RTP ports currently allocated |
| `ports_available` | integer | Number of available ports in the pool |
| `model_loaded` | boolean | Whether the STT model is loaded and ready |

**Example**:

```bash
curl http://localhost:8090/health
```

**Notes**:
- Use this endpoint for monitoring and load balancing health checks
- If `ports_available` is 0, new session requests will fail with 503
- If `model_loaded` is false, the server is not ready (startup still in progress)

---

### 4. List Active Sessions

Get information about all currently active transcription sessions.

**Endpoint**: `GET /sessions`

**Request**: No body required

**Response**: `200 OK`

```json
{
  "sessions": [
    {
      "call_id": "call-123",
      "speaker": "caller",
      "rtp_port": 40001,
      "started_at": "2026-05-08T10:30:00.123456",
      "segments_sent": 5,
      "last_activity": "2026-05-08T10:30:15.789012"
    },
    {
      "call_id": "call-123",
      "speaker": "agent",
      "rtp_port": 40002,
      "started_at": "2026-05-08T10:30:01.234567",
      "segments_sent": 3,
      "last_activity": "2026-05-08T10:30:14.567890"
    }
  ]
}
```

**Response Fields**:

| Field | Type | Description |
|-------|------|-------------|
| `sessions` | array | List of active session objects |

**Session Object Fields**:

| Field | Type | Description |
|-------|------|-------------|
| `call_id` | string | Call identifier |
| `speaker` | string | Speaker type: `"agent"` or `"caller"` |
| `rtp_port` | integer | Allocated RTP port |
| `started_at` | string (ISO 8601) | Session start timestamp |
| `segments_sent` | integer | Number of transcript segments sent via callback |
| `last_activity` | string (ISO 8601) | Timestamp of last audio packet or transcript |

**Example**:

```bash
curl http://localhost:8090/sessions
```

**Notes**:
- Returns empty array if no sessions are active
- Useful for debugging and monitoring
- `last_activity` updates when audio is received or transcripts are sent

---

## Webhook Callback

When speech is detected and transcribed, the server sends an HTTP POST request to the `callback_url` specified in the session start request.

### Callback Request

**Method**: `POST`

**Headers**:

```
Content-Type: application/json
X-Signature: <hmac-sha256-hex>  (if signing_secret is configured)
```

**Body**:

```json
{
  "call_id": "call-123",
  "speaker": "caller",
  "text": "xin chào",
  "start_ms": 1000,
  "end_ms": 2500,
  "confidence": 0.95
}
```

**Fields**:

| Field | Type | Description |
|-------|------|-------------|
| `call_id` | string | Call identifier from session start |
| `speaker` | string | Speaker type: `"agent"` or `"caller"` |
| `text` | string | Transcribed text (Vietnamese) |
| `start_ms` | integer | Segment start time in milliseconds (relative to session start) |
| `end_ms` | integer | Segment end time in milliseconds (relative to session start) |
| `confidence` | float | Transcription confidence score (0.0 - 1.0) |

### HMAC Signature Verification

If `callback.signing_secret` is configured in `config.yaml`, the server includes an `X-Signature` header with an HMAC-SHA256 signature of the request body.

**Verification (Python)**:

```python
import hmac
import hashlib

def verify_signature(body: bytes, signature: str, secret: str) -> bool:
    expected = hmac.new(
        secret.encode(),
        body,
        hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)

# In your webhook handler:
signature = request.headers.get("X-Signature")
if signature:
    if not verify_signature(request.body, signature, YOUR_SECRET):
        return 401  # Unauthorized
```

**Verification (Node.js)**:

```javascript
const crypto = require('crypto');

function verifySignature(body, signature, secret) {
  const expected = crypto
    .createHmac('sha256', secret)
    .update(body)
    .digest('hex');
  return crypto.timingSafeEqual(
    Buffer.from(expected),
    Buffer.from(signature)
  );
}

// In your webhook handler:
const signature = req.headers['x-signature'];
if (signature) {
  if (!verifySignature(req.body, signature, YOUR_SECRET)) {
    return res.status(401).send('Invalid signature');
  }
}
```

### Callback Response

Your webhook endpoint should respond with:

**Success**: `200 OK` (or any 2xx status code)

**Failure**: Any non-2xx status code

### Retry Logic

The server automatically retries failed callbacks:

- **Retries on**:
  - Network errors (timeout, connection refused)
  - 5xx server errors
  - 429 Too Many Requests
  - 408 Request Timeout

- **Does not retry on**:
  - 2xx success responses
  - 4xx client errors (except 408, 429)

- **Retry behavior**:
  - Number of retries: Configured in `config.yaml` (`callback.retries`)
  - Backoff: Exponential (0.1s, 0.2s, 0.4s, ...)
  - Timeout: Configured in `config.yaml` (`callback.timeout_seconds`)

**Example webhook handler (FastAPI)**:

```python
from fastapi import FastAPI, Request, HTTPException
import hmac
import hashlib

app = FastAPI()

SIGNING_SECRET = "your-secret-here"

@app.post("/webhook")
async def webhook(request: Request):
    # Read raw body for signature verification
    body = await request.body()
    
    # Verify signature if present
    signature = request.headers.get("x-signature")
    if signature:
        expected = hmac.new(
            SIGNING_SECRET.encode(),
            body,
            hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(expected, signature):
            raise HTTPException(status_code=401, detail="Invalid signature")
    
    # Parse JSON
    data = await request.json()
    
    # Process transcript
    print(f"Transcript: {data['text']}")
    print(f"Call: {data['call_id']}, Speaker: {data['speaker']}")
    print(f"Time: {data['start_ms']}ms - {data['end_ms']}ms")
    print(f"Confidence: {data['confidence']}")
    
    # Store in database, forward to another service, etc.
    
    return {"status": "ok"}
```

---

## Error Handling

All error responses follow the FastAPI standard format:

```json
{
  "detail": "Error message"
}
```

For validation errors (422):

```json
{
  "detail": [
    {
      "loc": ["body", "field_name"],
      "msg": "Error description",
      "type": "error_type"
    }
  ]
}
```

### Common HTTP Status Codes

| Code | Meaning | When it occurs |
|------|---------|----------------|
| 200 | OK | Request succeeded |
| 409 | Conflict | Session already exists |
| 422 | Unprocessable Entity | Invalid request body (validation error) |
| 503 | Service Unavailable | No available resources (ports exhausted, max sessions reached) |

---

## Rate Limits

Currently, there are no explicit rate limits. However, the server has natural limits:

- **Max concurrent sessions**: Configured in `config.yaml` (`rtp.max_sessions`)
- **Port pool size**: Determined by `rtp.port_range`

When these limits are reached, new session requests will fail with `503 Service Unavailable`.

---

## Best Practices

### Session Management

1. **Always stop sessions**: Call `/session/stop` when calls end to free resources
2. **Handle 409 conflicts**: If you get a 409, the session already exists (idempotent retry)
3. **Monitor health**: Regularly check `/health` to ensure capacity
4. **Unique call_ids**: Use truly unique identifiers (UUID recommended)

### Audio Streaming

1. **Correct format**: Ensure audio is 8kHz telephony or slin16 (16kHz, mono, 16-bit PCM)
2. **RTP payload type**: Use payload type 10 for L16 audio
3. **Packet timing**: Send packets at regular intervals (typically 20ms)
4. **No silence suppression**: Send all audio, including silence (VAD is handled server-side)

### Webhook Handling

1. **Fast response**: Respond quickly (< 1 second) to avoid timeouts
2. **Async processing**: Queue transcripts for processing, don't block the webhook
3. **Verify signatures**: Always verify HMAC signatures in production
4. **Handle retries**: Implement idempotency (same transcript may be sent twice)
5. **Log failures**: Log webhook errors for debugging

### Error Recovery

1. **Retry on 503**: If session start fails with 503, wait and retry
2. **Exponential backoff**: Use exponential backoff for retries
3. **Circuit breaker**: Stop retrying after multiple consecutive failures
4. **Monitor logs**: Check `logs/stt.log` for detailed error information

---

## Examples

### Complete Session Lifecycle (Python)

```python
import requests
import socket
import time

# 1. Start session
response = requests.post(
    "http://localhost:8090/session/start",
    json={
        "call_id": "call-123",
        "speaker": "caller",
        "callback_url": "http://pbx.example.com/webhook",
        "sample_rate": 8000
    }
)
data = response.json()
rtp_port = data["rtp_port"]

print(f"Session started, send RTP to port {rtp_port}")

# 2. Send RTP audio (pseudo-code)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
# ... send RTP packets to ("localhost", rtp_port) ...

# 3. Receive transcripts via webhook (handled by your webhook server)

# 4. Stop session when call ends
time.sleep(30)  # Simulate call duration
response = requests.post(
    "http://localhost:8090/session/stop",
    json={
        "call_id": "call-123",
        "speaker": "caller"
    }
)
print(f"Session stopped: {response.json()}")
```

### Health Monitoring (Bash)

```bash
#!/bin/bash
# health_check.sh - Monitor GipSTT server health

while true; do
  response=$(curl -s http://localhost:8090/health)
  status=$(echo $response | jq -r '.status')
  active=$(echo $response | jq -r '.active_sessions')
  available=$(echo $response | jq -r '.ports_available')
  
  echo "[$(date)] Status: $status, Active: $active, Available: $available"
  
  if [ "$available" -lt 10 ]; then
    echo "WARNING: Low port availability!"
  fi
  
  sleep 10
done
```

---

## Troubleshooting

### Session start returns 503

**Cause**: Port pool exhausted or max sessions reached.

**Solution**:
- Check `/health` to see available ports
- Stop unused sessions with `/session/stop`
- Increase `rtp.port_range` in config.yaml
- Increase `rtp.max_sessions` if you have CPU capacity

### No webhook callbacks received

**Cause**: Audio not reaching server, VAD not detecting speech, or callback URL unreachable.

**Solution**:
- Verify RTP packets are being sent to the correct port
- Check audio format (must be slin16, 16kHz)
- Test callback URL: `curl -X POST <callback_url> -d '{"test": true}'`
- Check logs: `tail -f logs/stt.log`
- Lower VAD thresholds in config.yaml

### Webhook signature verification fails

**Cause**: Mismatch between server and client signing secrets.

**Solution**:
- Ensure `callback.signing_secret` in config.yaml matches your webhook secret
- Verify you're hashing the raw request body (not parsed JSON)
- Use `hmac.compare_digest()` for timing-safe comparison
- Check that signature is hex-encoded (not base64)

---

## API Versioning

Current version: **v1** (implicit, no version prefix in URLs)

Future versions will use URL prefixes: `/v2/session/start`, etc.

---

## Support

For issues and questions:
- Check server logs: `logs/stt.log`
- Review [README.md](../README.md) troubleshooting section
- See [DEPLOYMENT.md](DEPLOYMENT.md) for production setup
