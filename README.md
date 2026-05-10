# GipSTT Server

Real-time Vietnamese Speech-to-Text server for Asterisk PBX using Gipformer ONNX models.

## Features

- **Real-time transcription**: Receives RTP audio streams from Asterisk PBX (8kHz telephony or slin16 16kHz)
- **Vietnamese language**: Uses Gipformer 65M RNNT model optimized for Vietnamese speech
- **Voice Activity Detection**: Silero VAD for accurate speech boundary detection
- **Concurrent sessions**: Supports 10+ simultaneous transcription sessions
- **HTTP webhooks**: Delivers transcripts via HTTP callbacks with retry logic and optional HMAC signing
- **Production-ready**: Thread-safe port management, structured logging, health monitoring

## Requirements

- Python 3.11+
- 8kHz or 16kHz mono audio (8kHz telephony upsampled internally)
- Network access to receive RTP streams
- Outbound HTTP access for webhook callbacks

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd GipSTT
```

### 2. Create virtual environment

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -e ".[dev]"
```

This will install:
- FastAPI and Uvicorn for the HTTP API
- sherpa-onnx for ONNX inference
- silero-vad for voice activity detection
- httpx for webhook callbacks
- Development tools (pytest, black, ruff)

## Configuration

Edit `config.yaml` to customize server behavior:

```yaml
http:
  host: "0.0.0.0"        # Listen address
  port: 8090             # HTTP API port

rtp:
  port_range: [40000, 41000]  # UDP port range for RTP
  max_sessions: 10            # Maximum concurrent sessions

vad:
  silence_threshold_ms: 500   # Silence duration to end segment
  speech_prob_threshold: 0.5  # VAD probability threshold
  min_segment_ms: 200         # Minimum segment duration

inference:
  thread_pool_size: 4         # Concurrent inference threads
  max_buffer_seconds: 30      # Maximum audio buffer duration
  min_confidence: 0.6         # Minimum confidence to send transcript

callback:
  timeout_seconds: 2          # HTTP callback timeout
  retries: 1                  # Number of retry attempts
  signing_secret: null        # Optional HMAC-SHA256 secret

model:
  hf_repo: "g-group-ai-lab/gipformer-65M-rnnt"
  cache_dir: "./models"       # Model download directory
  num_threads: 1              # ONNX runtime threads per recognizer

logging:
  level: "INFO"
  file: "./logs/stt.log"
  rotation:
    max_bytes: 10485760       # 10MB
    backup_count: 5
  format: "json"              # "json" or "text"
```

### Key Configuration Options

- **port_range**: Must not conflict with other services. Ensure firewall allows UDP traffic.
- **max_sessions**: Limit based on CPU capacity (each session uses 1 inference thread).
- **signing_secret**: Set this to enable HMAC signature verification on callbacks.
- **thread_pool_size**: Should match or exceed max_sessions for optimal performance.

## Running the Server

### Development mode

```bash
python -m gipstt.main
```

Server starts on `http://0.0.0.0:8090` by default.

### Production mode

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for systemd service setup and production configuration.

## API Overview

The server exposes a REST API for session management. See [docs/API.md](docs/API.md) for complete documentation.
For AI/automation integration, use [docs/API_AGENT_GUIDE.md](docs/API_AGENT_GUIDE.md) (machine-focused flow and error handling).

### Quick Start

1. **Start a session**:
```bash
curl -X POST http://localhost:8090/session/start \
  -H "Content-Type: application/json" \
  -d '{
    "call_id": "call-123",
    "speaker": "caller",
    "callback_url": "http://your-pbx.com/webhook",
    "sample_rate": 8000
  }'
```

Use `8000` for telephony input or `16000` for native slin16.

Response:
```json
{
  "call_id": "call-123",
  "speaker": "caller",
  "rtp_port": 40001,
  "status": "listening"
}
```

2. **Send RTP audio** to the allocated port (40001 in this example)

3. **Receive transcripts** via webhook:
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

4. **Stop the session**:
```bash
curl -X POST http://localhost:8090/session/stop \
  -H "Content-Type: application/json" \
  -d '{
    "call_id": "call-123",
    "speaker": "caller"
  }'
```

### Health Check

```bash
curl http://localhost:8090/health
```

Response:
```json
{
  "status": "ok",
  "active_sessions": 2,
  "ports_in_use": 2,
  "ports_available": 998,
  "model_loaded": true
}
```

## Testing

Run the full test suite:

```bash
pytest
```

Run with verbose output:

```bash
pytest -v
```

Run specific test file:

```bash
pytest tests/test_session_manager.py -v
```

## Troubleshooting

### Model download fails

**Symptom**: Server fails to start with HuggingFace download errors.

**Solution**: 
- Check internet connectivity
- Verify HuggingFace Hub is accessible
- Try manual download: `huggingface-cli download g-group-ai-lab/gipformer-65M-rnnt`

### Port allocation errors

**Symptom**: `503 Service Unavailable` when starting sessions.

**Solution**:
- Check `rtp.port_range` in config.yaml
- Ensure ports are not in use: `netstat -an | grep 40000`
- Verify firewall allows UDP traffic on port range
- Increase port range if running many concurrent sessions

### No transcripts received

**Symptom**: Session starts but no webhook callbacks arrive.

**Solution**:
- Verify RTP audio is being sent to the correct port
- Check audio format is slin16 (16kHz, mono, 16-bit PCM) or set `sample_rate=8000` for telephony input
- Inspect logs: `tail -f logs/stt.log`
- Test callback URL manually: `curl -X POST <callback_url> -d '{"test": true}'`
- Check VAD thresholds in config (may be too strict)

### Webhook callback failures

**Symptom**: Transcripts generated but callbacks fail.

**Solution**:
- Verify callback URL is reachable from server
- Check callback endpoint returns 2xx status code
- Increase `callback.timeout_seconds` if endpoint is slow
- Review callback logs in `logs/stt.log`
- If using `signing_secret`, verify HMAC signature validation

### High CPU usage

**Symptom**: Server consumes excessive CPU.

**Solution**:
- Reduce `inference.thread_pool_size` to match CPU cores
- Limit `rtp.max_sessions` based on capacity
- Check for audio loops (same audio being sent repeatedly)
- Monitor with: `top -p $(pgrep -f gipstt)`

### Memory leaks

**Symptom**: Memory usage grows over time.

**Solution**:
- Ensure sessions are properly stopped after calls end
- Check for orphaned sessions: `curl http://localhost:8090/sessions`
- Restart server periodically in production (see systemd service)
- Review `inference.max_buffer_seconds` (lower = less memory)

## Architecture

```
┌─────────────┐
│   Asterisk  │
│     PBX     │
└──────┬──────┘
       │ RTP (UDP)
       ▼
┌─────────────────────────────────────┐
│         GipSTT Server               │
│                                     │
│  ┌──────────┐    ┌──────────────┐  │
│  │   HTTP   │    │ RTP Sessions │  │
│  │   API    │◄───┤   Manager    │  │
│  └──────────┘    └───────┬──────┘  │
│                          │          │
│  ┌──────────┐    ┌───────▼──────┐  │
│  │   VAD    │◄───┤ Audio Buffer │  │
│  └─────┬────┘    └──────────────┘  │
│        │                            │
│  ┌─────▼─────┐   ┌──────────────┐  │
│  │ Gipformer │   │   Callback   │  │
│  │  Engine   │──►│    Client    │  │
│  └───────────┘   └──────┬───────┘  │
│                          │          │
└──────────────────────────┼──────────┘
                           │ HTTP
                           ▼
                    ┌──────────────┐
                    │  Your PBX    │
                    │   Webhook    │
                    └──────────────┘
```

## License

MIT

## Support

For issues and questions:
- Check [docs/API.md](docs/API.md) for API details
- Check [docs/API_AGENT_GUIDE.md](docs/API_AGENT_GUIDE.md) for AI-agent integration workflow
- Review [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for production setup
- See troubleshooting section above
- Check logs in `logs/stt.log`
