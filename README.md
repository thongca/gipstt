# GipSTT Server

Real-time Vietnamese Speech-to-Text server for Asterisk PBX using Gipformer ONNX.

## Features

- Receives RTP audio streams (slin16, 16kHz) from Asterisk
- Transcribes Vietnamese speech using Gipformer 65M RNNT model
- Silero VAD for speech boundary detection
- HTTP webhook callbacks with retry
- Supports 10+ concurrent sessions

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Configuration

Edit `config.yaml` to customize ports, model paths, and thresholds.

## Running

```bash
python -m gipstt.main
```

Server starts on `http://0.0.0.0:8090`.

## API

- `POST /session/start` - Start transcription session
- `POST /session/stop` - Stop session
- `GET /health` - Health check
- `GET /sessions` - List active sessions

See `docs/superpowers/specs/2026-05-06-gipstt-design.md` for full API spec.

## Testing

```bash
pytest
```

## License

MIT
