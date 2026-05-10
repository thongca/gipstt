"""Unit tests for API request/response schemas."""

import pytest
from datetime import datetime
from pydantic import ValidationError

from gipstt.api.schemas import (
    SessionStartRequest,
    SessionStartResponse,
    SessionStopRequest,
    SessionStopResponse,
    HealthResponse,
    SessionInfo,
    SessionsResponse,
)


class TestSessionStartRequest:
    """Test SessionStartRequest schema validation."""

    def test_valid_request(self):
        """Test valid session start request."""
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "callback_url": "http://localhost:8080/callback",
            "sample_rate": 16000,
        }
        request = SessionStartRequest(**data)
        assert request.call_id == "test-call-123"
        assert request.speaker == "agent"
        assert "localhost:8080/callback" in str(request.callback_url)
        assert request.sample_rate == 16000

    def test_invalid_speaker(self):
        """Test invalid speaker value."""
        data = {
            "call_id": "test-call-123",
            "speaker": "invalid",
            "callback_url": "http://localhost:8080/callback",
            "sample_rate": 16000,
        }
        with pytest.raises(ValidationError) as exc_info:
            SessionStartRequest(**data)
        assert "speaker" in str(exc_info.value)

    def test_invalid_callback_url(self):
        """Test invalid callback URL."""
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "callback_url": "not-a-url",
            "sample_rate": 16000,
        }
        with pytest.raises(ValidationError) as exc_info:
            SessionStartRequest(**data)
        assert "callback_url" in str(exc_info.value)

    def test_valid_sample_rate_8000(self):
        """Test 8000Hz sample rate is accepted."""
        data = {
            "call_id": "test-call-8000",
            "speaker": "agent",
            "callback_url": "http://localhost:8080/callback",
            "sample_rate": 8000,
        }
        request = SessionStartRequest(**data)
        assert request.sample_rate == 8000

    def test_invalid_sample_rate(self):
        """Test invalid sample rate."""
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "callback_url": "http://localhost:8080/callback",
            "sample_rate": 11025,
        }
        with pytest.raises(ValidationError) as exc_info:
            SessionStartRequest(**data)
        assert "sample_rate" in str(exc_info.value)

    def test_caller_speaker(self):
        """Test caller speaker value."""
        data = {
            "call_id": "test-call-456",
            "speaker": "caller",
            "callback_url": "https://example.com/webhook",
            "sample_rate": 16000,
        }
        request = SessionStartRequest(**data)
        assert request.speaker == "caller"


class TestSessionStartResponse:
    """Test SessionStartResponse schema."""

    def test_valid_response(self):
        """Test valid session start response."""
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "rtp_port": 10000,
            "status": "started",
        }
        response = SessionStartResponse(**data)
        assert response.call_id == "test-call-123"
        assert response.speaker == "agent"
        assert response.rtp_port == 10000
        assert response.status == "started"

    def test_port_range_validation(self):
        """Test RTP port range validation."""
        # Valid port
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "rtp_port": 20000,
            "status": "started",
        }
        response = SessionStartResponse(**data)
        assert response.rtp_port == 20000

        # Invalid port - too low
        data["rtp_port"] = 1023
        with pytest.raises(ValidationError) as exc_info:
            SessionStartResponse(**data)
        assert "rtp_port" in str(exc_info.value)

        # Invalid port - too high
        data["rtp_port"] = 65536
        with pytest.raises(ValidationError) as exc_info:
            SessionStartResponse(**data)
        assert "rtp_port" in str(exc_info.value)


class TestSessionStopRequest:
    """Test SessionStopRequest schema."""

    def test_valid_request(self):
        """Test valid session stop request."""
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
        }
        request = SessionStopRequest(**data)
        assert request.call_id == "test-call-123"
        assert request.speaker == "agent"


class TestSessionStopResponse:
    """Test SessionStopResponse schema."""

    def test_valid_response(self):
        """Test valid session stop response."""
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "status": "stopped",
            "was_active": True,
        }
        response = SessionStopResponse(**data)
        assert response.call_id == "test-call-123"
        assert response.speaker == "agent"
        assert response.status == "stopped"
        assert response.was_active is True

    def test_not_found_response(self):
        """Test response when session not found."""
        data = {
            "call_id": "nonexistent",
            "speaker": "agent",
            "status": "not_found",
            "was_active": False,
        }
        response = SessionStopResponse(**data)
        assert response.status == "not_found"
        assert response.was_active is False


class TestHealthResponse:
    """Test HealthResponse schema."""

    def test_valid_response(self):
        """Test valid health response."""
        data = {
            "status": "healthy",
            "active_sessions": 5,
            "ports_in_use": 5,
            "ports_available": 95,
            "model_loaded": True,
        }
        response = HealthResponse(**data)
        assert response.status == "healthy"
        assert response.active_sessions == 5
        assert response.ports_in_use == 5
        assert response.ports_available == 95
        assert response.model_loaded is True

    def test_non_negative_validation(self):
        """Test non-negative integer validation."""
        data = {
            "status": "healthy",
            "active_sessions": -1,
            "ports_in_use": 0,
            "ports_available": 100,
            "model_loaded": True,
        }
        with pytest.raises(ValidationError) as exc_info:
            HealthResponse(**data)
        assert "active_sessions" in str(exc_info.value)


class TestSessionInfo:
    """Test SessionInfo schema."""

    def test_valid_session_info(self):
        """Test valid session info."""
        now = datetime.now()
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "rtp_port": 10000,
            "started_at": now,
            "segments_sent": 10,
            "last_activity": now,
        }
        info = SessionInfo(**data)
        assert info.call_id == "test-call-123"
        assert info.speaker == "agent"
        assert info.rtp_port == 10000
        assert info.started_at == now
        assert info.segments_sent == 10
        assert info.last_activity == now

    def test_non_negative_segments(self):
        """Test non-negative segments validation."""
        now = datetime.now()
        data = {
            "call_id": "test-call-123",
            "speaker": "agent",
            "rtp_port": 10000,
            "started_at": now,
            "segments_sent": -5,
            "last_activity": now,
        }
        with pytest.raises(ValidationError) as exc_info:
            SessionInfo(**data)
        assert "segments_sent" in str(exc_info.value)


class TestSessionsResponse:
    """Test SessionsResponse schema."""

    def test_valid_response(self):
        """Test valid sessions response."""
        now = datetime.now()
        data = {
            "sessions": [
                {
                    "call_id": "call-1",
                    "speaker": "agent",
                    "rtp_port": 10000,
                    "started_at": now,
                    "segments_sent": 5,
                    "last_activity": now,
                },
                {
                    "call_id": "call-2",
                    "speaker": "caller",
                    "rtp_port": 10002,
                    "started_at": now,
                    "segments_sent": 3,
                    "last_activity": now,
                },
            ]
        }
        response = SessionsResponse(**data)
        assert len(response.sessions) == 2
        assert response.sessions[0].call_id == "call-1"
        assert response.sessions[1].call_id == "call-2"

    def test_empty_sessions(self):
        """Test empty sessions list."""
        data = {"sessions": []}
        response = SessionsResponse(**data)
        assert len(response.sessions) == 0
