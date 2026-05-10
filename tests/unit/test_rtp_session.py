"""Unit tests for RTP session with VAD and inference pipeline."""

import asyncio
import struct
import numpy as np
import pytest
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime
from scipy.signal import resample_poly

from gipstt.session.rtp_session import RTPProtocol, RTPSession
from gipstt.inference.silero_vad import VadState, VadResult
from gipstt.inference.gipformer_engine import TranscriptResult


@pytest.fixture
def mock_config():
    """Mock Settings config"""
    config = Mock()
    config.vad.min_segment_ms = 300
    config.inference.max_buffer_seconds = 30
    config.inference.min_confidence = 0.0
    return config


@pytest.fixture
def mock_vad():
    """Mock SileroVAD"""
    vad = Mock()
    vad.process = Mock(return_value=VadResult(
        speech_prob=0.8,
        state=VadState.SPEAKING,
        silence_detected=False
    ))
    return vad


@pytest.fixture
def mock_engine():
    """Mock GipformerEngine"""
    engine = Mock()
    engine.transcribe = Mock(return_value=TranscriptResult(
        text="hello world",
        confidence=None,
        duration_ms=50
    ))
    return engine


@pytest.fixture
def mock_callback_client():
    """Mock CallbackClient"""
    client = AsyncMock()
    client.send = AsyncMock()
    return client


@pytest.fixture
def event_loop():
    """Create event loop for tests"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def rtp_protocol(mock_vad, mock_engine, mock_callback_client, mock_config, event_loop):
    """Create RTPProtocol instance with mocks"""
    executor = Mock()

    protocol = RTPProtocol(
        call_id="test123",
        speaker="agent",
        callback_url="http://test/webhook",
        sample_rate=16000,
        vad=mock_vad,
        engine=mock_engine,
        callback_client=mock_callback_client,
        loop=event_loop,
        executor=executor,
        config=mock_config,
    )
    return protocol


def test_protocol_initialization(rtp_protocol):
    """Protocol initializes with correct attributes"""
    assert rtp_protocol.call_id == "test123"
    assert rtp_protocol.speaker == "agent"
    assert rtp_protocol.callback_url == "http://test/webhook"
    assert rtp_protocol.input_sample_rate == 16000
    assert rtp_protocol.segments_sent == 0
    assert rtp_protocol.stopping is False
    assert rtp_protocol.inference_lock is not None


def test_connection_made(rtp_protocol):
    """connection_made sets transport"""
    mock_transport = Mock()
    rtp_protocol.connection_made(mock_transport)
    assert rtp_protocol.transport == mock_transport


def test_datagram_received_parses_rtp(rtp_protocol, mock_vad):
    """datagram_received parses RTP and processes audio"""
    # Create valid RTP packet with PCM payload
    header = struct.pack(
        "!BBHII",
        0b10000000,  # V=2, P=0, X=0, CC=0
        0,           # M=0, PT=0
        100,         # sequence
        1000,        # timestamp
        12345,       # ssrc
    )

    # PCM payload: 160 samples (10ms @ 16kHz)
    audio_samples = np.random.randint(-32768, 32767, 160, dtype=np.int16)
    payload = audio_samples.tobytes()
    packet = header + payload

    rtp_protocol.datagram_received(packet, ("127.0.0.1", 5000))

    # VAD should be called (once we have 512 samples accumulated)
    assert rtp_protocol.audio_buffer.duration_ms() > 0


def test_datagram_received_triggers_vad(rtp_protocol, mock_vad):
    """datagram_received triggers VAD when 512 samples accumulated"""
    # Send enough packets to trigger VAD (512 samples = 32ms @ 16kHz)
    header = struct.pack("!BBHII", 0b10000000, 0, 100, 1000, 12345)

    # Send 4 packets of 160 samples each (640 samples total)
    for i in range(4):
        audio_samples = np.random.randint(-32768, 32767, 160, dtype=np.int16)
        packet = header + audio_samples.tobytes()
        rtp_protocol.datagram_received(packet, ("127.0.0.1", 5000))

    # VAD should have been called at least once (512 samples)
    assert mock_vad.process.call_count >= 1


def test_datagram_received_upsamples_8k_to_16k(
    mock_vad, mock_engine, mock_callback_client, mock_config, event_loop
):
    """8k RTP payload is upsampled to 16k internal buffer."""
    protocol = RTPProtocol(
        call_id="test123",
        speaker="agent",
        callback_url="http://test/webhook",
        sample_rate=8000,
        vad=mock_vad,
        engine=mock_engine,
        callback_client=mock_callback_client,
        loop=event_loop,
        executor=Mock(),
        config=mock_config,
    )

    header = struct.pack("!BBHII", 0b10000000, 0, 100, 1000, 12345)
    audio_samples = np.random.randint(-32768, 32767, 160, dtype=np.int16)
    packet = header + audio_samples.tobytes()

    protocol.datagram_received(packet, ("127.0.0.1", 5000))

    assert protocol.audio_buffer.sample_rate == 16000
    assert protocol.audio_buffer.duration_ms() == pytest.approx(20.0, abs=1e-6)


def test_8k_resample_is_chunk_continuous(
    mock_vad, mock_engine, mock_callback_client, mock_config, event_loop
):
    """Two chunk 8k conversion stays close to one-shot conversion."""
    protocol = RTPProtocol(
        call_id="test123",
        speaker="agent",
        callback_url="http://test/webhook",
        sample_rate=8000,
        vad=mock_vad,
        engine=mock_engine,
        callback_client=mock_callback_client,
        loop=event_loop,
        executor=Mock(),
        config=mock_config,
    )

    rng = np.random.default_rng(42)
    audio_int16 = rng.integers(-30000, 30001, size=320, dtype=np.int16)

    chunk1 = audio_int16[:160].tobytes()
    chunk2 = audio_int16[160:].tobytes()

    chunked = np.concatenate(
        [
            protocol._normalize_and_resample_payload(chunk1),
            protocol._normalize_and_resample_payload(chunk2),
        ]
    )

    full_signal = audio_int16.astype(np.float32) / 32768.0
    one_shot = resample_poly(full_signal, 2, 1).astype(np.float32)

    assert chunked.shape == one_shot.shape
    assert np.quantile(np.abs(chunked - one_shot), 0.99) < 0.02


def test_protocol_rejects_unsupported_input_sample_rate(
    mock_vad, mock_engine, mock_callback_client, mock_config, event_loop
):
    """Unsupported sample rate is rejected at protocol creation time."""
    with pytest.raises(ValueError, match="Unsupported input sample rate: 12000. Supported sample rates: 8000, 16000"):
        RTPProtocol(
            call_id="test123",
            speaker="agent",
            callback_url="http://test/webhook",
            sample_rate=12000,
            vad=mock_vad,
            engine=mock_engine,
            callback_client=mock_callback_client,
            loop=event_loop,
            executor=Mock(),
            config=mock_config,
        )


def test_silence_detection_triggers_inference(rtp_protocol, mock_vad, mock_engine):
    """Silence detection triggers inference task"""
    # Configure VAD to return silence detected
    mock_vad.process.return_value = VadResult(
        speech_prob=0.2,
        state=VadState.IDLE,
        silence_detected=True
    )

    # Send enough audio to meet min_segment_ms (300ms = 4800 samples)
    header = struct.pack("!BBHII", 0b10000000, 0, 100, 1000, 12345)

    # Send 30 packets of 160 samples (4800 samples = 300ms)
    for i in range(30):
        audio_samples = np.random.randint(-32768, 32767, 160, dtype=np.int16)
        packet = header + audio_samples.tobytes()
        rtp_protocol.datagram_received(packet, ("127.0.0.1", 5000))

    # Buffer should be cleared after silence detection
    # (Note: actual inference happens async, so we can't verify it here)
    assert rtp_protocol.audio_buffer.duration_ms() < 100  # Should be mostly cleared


def test_short_segment_skipped(rtp_protocol, mock_vad):
    """Short segments below min_segment_ms are skipped"""
    # Configure VAD to return silence detected
    mock_vad.process.return_value = VadResult(
        speech_prob=0.2,
        state=VadState.IDLE,
        silence_detected=True
    )

    # Send only 2 packets (320 samples = 20ms, below 300ms threshold)
    header = struct.pack("!BBHII", 0b10000000, 0, 100, 1000, 12345)
    for i in range(2):
        audio_samples = np.random.randint(-32768, 32767, 160, dtype=np.int16)
        packet = header + audio_samples.tobytes()
        rtp_protocol.datagram_received(packet, ("127.0.0.1", 5000))

    # Buffer should be cleared but no inference triggered
    assert rtp_protocol.segments_sent == 0


@pytest.mark.asyncio
async def test_process_segment_runs_inference(rtp_protocol, mock_engine, mock_callback_client):
    """_process_segment runs inference and sends callback"""
    audio = np.random.randn(4800).astype(np.float32)  # 300ms

    # Mock run_in_executor to return result directly
    async def mock_run_in_executor(executor, func, *args):
        return func(*args)

    rtp_protocol.loop.run_in_executor = mock_run_in_executor

    await rtp_protocol._process_segment(audio, 0.0, 300.0)

    # Engine should be called
    mock_engine.transcribe.assert_called_once()

    # Callback should be sent
    mock_callback_client.send.assert_called_once()
    call_args = mock_callback_client.send.call_args
    payload = call_args[0][0]  # First positional argument is the payload
    assert payload.call_id == "test123"
    assert payload.speaker == "agent"
    assert payload.text == "hello world"


@pytest.mark.asyncio
async def test_process_segment_skips_empty_text(rtp_protocol, mock_engine, mock_callback_client):
    """_process_segment skips callback for empty text"""
    mock_engine.transcribe.return_value = TranscriptResult(
        text="",
        confidence=None,
        duration_ms=50
    )

    audio = np.random.randn(4800).astype(np.float32)

    async def mock_run_in_executor(executor, func, *args):
        return func(*args)

    rtp_protocol.loop.run_in_executor = mock_run_in_executor

    await rtp_protocol._process_segment(audio, 0.0, 300.0)

    # Callback should NOT be sent
    mock_callback_client.send.assert_not_called()


@pytest.mark.asyncio
async def test_rtp_session_lifecycle():
    """RTPSession binds UDP socket and cleans up"""
    # This is more of an integration test - just verify basic structure
    mock_vad = Mock()
    mock_engine = Mock()
    mock_callback = AsyncMock()
    mock_executor = Mock()
    mock_config = Mock()
    mock_config.vad.min_segment_ms = 300
    mock_config.inference.max_buffer_seconds = 30

    loop = asyncio.get_event_loop()

    session = RTPSession(
        call_id="test123",
        speaker="agent",
        callback_url="http://test",
        sample_rate=8000,
        rtp_port=40000,
        vad=mock_vad,
        engine=mock_engine,
        callback_client=mock_callback,
        loop=loop,
        executor=mock_executor,
        config=mock_config,
    )

    assert session.call_id == "test123"
    assert session.speaker == "agent"
    assert session.rtp_port == 40000
    assert session.protocol.input_sample_rate == 8000
    assert session.protocol is not None
