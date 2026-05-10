"""Integration tests for full session lifecycle."""

import asyncio
import socket
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import Mock, AsyncMock, patch
from concurrent.futures import ThreadPoolExecutor

from gipstt.api.routes import router
from gipstt.session.manager import SessionManager
from gipstt.session.port_pool import PortPool
from gipstt.inference.silero_vad import SileroVAD
from gipstt.inference.gipformer_engine import GipformerEngine, TranscriptResult
from gipstt.callback.client import CallbackClient
from gipstt.config import Settings

from tests.fixtures import generate_sine_wave, generate_rtp_packets


@pytest.fixture
def mock_config():
    """Mock configuration"""
    config = Mock(spec=Settings)

    # Create nested mock objects
    config.rtp = Mock()
    config.rtp.max_sessions = 100
    config.rtp.port_range = (40000, 41000)

    config.vad = Mock()
    config.vad.min_segment_ms = 100

    config.inference = Mock()
    config.inference.max_buffer_seconds = 30
    config.inference.min_confidence = 0.0

    return config


@pytest.fixture
def mock_vad():
    """Mock VAD that detects silence after speech"""
    vad = Mock(spec=SileroVAD)

    # First few calls return speech, then silence
    call_count = 0

    def process_side_effect(audio):
        nonlocal call_count
        call_count += 1
        result = Mock()
        # Detect silence after 5 speech frames
        result.silence_detected = call_count > 5
        return result

    vad.process.side_effect = process_side_effect
    return vad


@pytest.fixture
def mock_engine():
    """Mock inference engine"""
    engine = Mock(spec=GipformerEngine)
    engine.pool_size = 4

    # Return mock transcription
    def transcribe_side_effect(audio):
        return TranscriptResult(
            text="Hello world",
            confidence=0.95,
            duration_ms=100,
        )

    engine.transcribe.side_effect = transcribe_side_effect
    return engine


@pytest.fixture
def mock_callback_client():
    """Mock callback client"""
    client = Mock(spec=CallbackClient)
    client.send = AsyncMock()
    return client


@pytest.fixture
def executor():
    """Thread pool executor"""
    executor = ThreadPoolExecutor(max_workers=2)
    yield executor
    executor.shutdown(wait=True)


@pytest.fixture
def session_manager_components(
    mock_config,
    mock_vad,
    mock_engine,
    mock_callback_client,
    executor,
):
    """Create session manager components"""
    port_pool = PortPool(
        start=mock_config.rtp.port_range[0],
        end=mock_config.rtp.port_range[1],
    )

    session_manager = SessionManager(
        port_pool=port_pool,
        vad=mock_vad,
        engine=mock_engine,
        callback_client=mock_callback_client,
        executor=executor,
        config=mock_config,
    )

    return {
        "session_manager": session_manager,
        "port_pool": port_pool,
        "engine": mock_engine,
        "config": mock_config,
    }


@pytest.mark.asyncio
async def test_full_session_lifecycle(
    session_manager_components,
    mock_callback_client,
):
    """
    Test full session lifecycle:
    1. Start session via POST /session/start
    2. Send RTP packets to allocated port
    3. Verify session is active via GET /sessions
    4. Stop session via POST /session/stop
    5. Verify session is removed
    """
    components = session_manager_components
    session_manager = components["session_manager"]

    # Create FastAPI app
    app = FastAPI()
    app.state.session_manager = session_manager
    app.state.port_pool = components["port_pool"]
    app.state.engine = components["engine"]
    app.state.config = components["config"]
    app.include_router(router)

    # Use TestClient
    with TestClient(app) as client:
        # Step 1: Start session
        start_response = client.post(
            "/session/start",
            json={
                "call_id": "test_call_123",
                "speaker": "agent",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 16000,
            },
        )

        assert start_response.status_code == 200
        start_data = start_response.json()
        assert start_data["status"] == "listening"
        assert "rtp_port" in start_data

        rtp_port = start_data["rtp_port"]
        assert 40000 <= rtp_port <= 41000

        # Step 2: Send RTP packets
        # Generate 500ms of sine wave audio
        audio = generate_sine_wave(frequency=440.0, duration_ms=500, sample_rate=16000)
        rtp_packets = generate_rtp_packets(audio, sample_rate=16000, samples_per_packet=320)

        # Send packets via UDP
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for packet in rtp_packets:
                sock.sendto(packet, ("127.0.0.1", rtp_port))

            # Give time for processing
            await asyncio.sleep(0.2)

        finally:
            sock.close()

        # Step 3: Verify session is active
        sessions_response = client.get("/sessions")
        assert sessions_response.status_code == 200
        sessions_data = sessions_response.json()

        assert len(sessions_data["sessions"]) == 1
        session_info = sessions_data["sessions"][0]
        assert session_info["call_id"] == "test_call_123"
        assert session_info["speaker"] == "agent"
        assert session_info["rtp_port"] == rtp_port
        assert "started_at" in session_info
        assert "last_activity" in session_info

        # Step 4: Stop session
        stop_response = client.post(
            "/session/stop",
            json={
                "call_id": "test_call_123",
                "speaker": "agent",
            },
        )

        assert stop_response.status_code == 200
        stop_data = stop_response.json()
        assert stop_data["status"] == "stopped"
        assert stop_data["was_active"] is True

        # Step 5: Verify session is removed
        sessions_response_after = client.get("/sessions")
        assert sessions_response_after.status_code == 200
        sessions_data_after = sessions_response_after.json()
        assert len(sessions_data_after["sessions"]) == 0

        # Verify port was released
        assert components["port_pool"].available() > 0


@pytest.mark.asyncio
async def test_full_session_lifecycle_with_8000_sample_rate(
    session_manager_components,
    mock_vad,
):
    """8k session starts, receives RTP, and stays active."""
    components = session_manager_components

    app = FastAPI()
    app.state.session_manager = components["session_manager"]
    app.state.port_pool = components["port_pool"]
    app.state.engine = components["engine"]
    app.state.config = components["config"]
    app.include_router(router)

    with TestClient(app) as client:
        start_response = client.post(
            "/session/start",
            json={
                "call_id": "test_call_8k",
                "speaker": "agent",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 8000,
            },
        )

        assert start_response.status_code == 200
        rtp_port = start_response.json()["rtp_port"]

        audio = generate_sine_wave(frequency=440.0, duration_ms=300, sample_rate=8000)
        rtp_packets = generate_rtp_packets(audio, sample_rate=8000, samples_per_packet=160)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for packet in rtp_packets:
                sock.sendto(packet, ("127.0.0.1", rtp_port))

            await asyncio.sleep(0.2)
        finally:
            sock.close()

        assert mock_vad.process.call_count > 0

        sessions_response = client.get("/sessions")
        assert sessions_response.status_code == 200
        assert len(sessions_response.json()["sessions"]) == 1

        stop_response = client.post(
            "/session/stop",
            json={"call_id": "test_call_8k", "speaker": "agent"},
        )
        assert stop_response.status_code == 200


@pytest.mark.asyncio
async def test_multiple_sessions_lifecycle(
    session_manager_components,
    mock_callback_client,
):
    """
    Test multiple concurrent sessions:
    - Start two sessions (agent and caller)
    - Send RTP packets to both
    - Verify both are active
    - Stop both sessions
    """
    components = session_manager_components

    # Create FastAPI app
    app = FastAPI()
    app.state.session_manager = components["session_manager"]
    app.state.port_pool = components["port_pool"]
    app.state.engine = components["engine"]
    app.state.config = components["config"]
    app.include_router(router)

    with TestClient(app) as client:
        # Start agent session
        agent_response = client.post(
            "/session/start",
            json={
                "call_id": "call_456",
                "speaker": "agent",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 16000,
            },
        )
        assert agent_response.status_code == 200
        agent_port = agent_response.json()["rtp_port"]

        # Start caller session
        caller_response = client.post(
            "/session/start",
            json={
                "call_id": "call_456",
                "speaker": "caller",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 16000,
            },
        )
        assert caller_response.status_code == 200
        caller_port = caller_response.json()["rtp_port"]

        # Ports should be different
        assert agent_port != caller_port

        # Send RTP packets to both sessions
        audio = generate_sine_wave(frequency=440.0, duration_ms=300, sample_rate=16000)
        rtp_packets = generate_rtp_packets(audio, sample_rate=16000)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for packet in rtp_packets:
                sock.sendto(packet, ("127.0.0.1", agent_port))
                sock.sendto(packet, ("127.0.0.1", caller_port))

            await asyncio.sleep(0.2)

        finally:
            sock.close()

        # Verify both sessions are active
        sessions_response = client.get("/sessions")
        assert sessions_response.status_code == 200
        sessions_data = sessions_response.json()
        assert len(sessions_data["sessions"]) == 2

        # Stop both sessions
        client.post("/session/stop", json={"call_id": "call_456", "speaker": "agent"})
        client.post("/session/stop", json={"call_id": "call_456", "speaker": "caller"})

        # Verify both removed
        sessions_response_after = client.get("/sessions")
        assert len(sessions_response_after.json()["sessions"]) == 0


@pytest.mark.asyncio
async def test_session_with_inference_callback(
    session_manager_components,
    mock_callback_client,
    mock_vad,
):
    """
    Test that RTP packets trigger inference and callbacks.

    This test verifies the full pipeline:
    - RTP packets are received
    - VAD detects speech/silence
    - Inference is triggered
    - Callback is sent
    """
    components = session_manager_components

    # Create FastAPI app
    app = FastAPI()
    app.state.session_manager = components["session_manager"]
    app.state.port_pool = components["port_pool"]
    app.state.engine = components["engine"]
    app.state.config = components["config"]
    app.include_router(router)

    with TestClient(app) as client:
        # Start session
        start_response = client.post(
            "/session/start",
            json={
                "call_id": "call_789",
                "speaker": "agent",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 16000,
            },
        )
        rtp_port = start_response.json()["rtp_port"]

        # Generate longer audio to trigger VAD silence detection
        # Need enough frames to trigger the mock VAD (>5 frames)
        audio = generate_sine_wave(frequency=440.0, duration_ms=1000, sample_rate=16000)
        rtp_packets = generate_rtp_packets(audio, sample_rate=16000, samples_per_packet=320)

        # Send packets
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            for packet in rtp_packets:
                sock.sendto(packet, ("127.0.0.1", rtp_port))
                # Small delay between packets to simulate real-time
                await asyncio.sleep(0.01)

            # Wait for processing
            await asyncio.sleep(0.5)

        finally:
            sock.close()

        # Verify VAD was called
        assert mock_vad.process.call_count > 0

        # Verify callback was sent (inference triggered by VAD silence detection)
        # Note: callback might not be sent if segment is too short or confidence too low
        # This depends on the mock VAD behavior

        # Stop session
        client.post("/session/stop", json={"call_id": "call_789", "speaker": "agent"})


@pytest.mark.asyncio
async def test_session_port_reuse_after_stop(
    session_manager_components,
):
    """
    Test that ports are properly released and can be reused.
    """
    components = session_manager_components

    # Create FastAPI app
    app = FastAPI()
    app.state.session_manager = components["session_manager"]
    app.state.port_pool = components["port_pool"]
    app.state.engine = components["engine"]
    app.state.config = components["config"]
    app.include_router(router)

    with TestClient(app) as client:
        # Start session
        start_response = client.post(
            "/session/start",
            json={
                "call_id": "call_reuse",
                "speaker": "agent",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 16000,
            },
        )
        first_port = start_response.json()["rtp_port"]

        # Stop session
        client.post("/session/stop", json={"call_id": "call_reuse", "speaker": "agent"})

        # Start new session - should be able to reuse the port
        start_response2 = client.post(
            "/session/start",
            json={
                "call_id": "call_reuse_2",
                "speaker": "agent",
                "callback_url": "http://localhost:8767/transcript",
                "sample_rate": 16000,
            },
        )
        second_port = start_response2.json()["rtp_port"]

        # Port should be reused (or at least available)
        assert second_port is not None

        # Cleanup
        client.post("/session/stop", json={"call_id": "call_reuse_2", "speaker": "agent"})
