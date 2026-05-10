"""Integration tests for FastAPI routes."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, AsyncMock


@pytest.fixture
def mock_app_state():
    """Mock application state"""
    state = Mock()
    state.session_manager = Mock()
    state.port_pool = Mock()
    state.config = Mock()
    return state


def test_health_endpoint(mock_app_state):
    """GET /health returns status"""
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager
    app.state.port_pool = mock_app_state.port_pool
    app.state.engine = Mock(pool_size=4)

    mock_app_state.session_manager.active_count.return_value = 3
    mock_app_state.port_pool.available.return_value = 997

    app.include_router(router)
    client = TestClient(app)

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["active_sessions"] == 3
    assert data["ports_available"] == 997


def test_session_start_success(mock_app_state):
    """POST /session/start creates session"""
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager

    mock_app_state.session_manager.create_session = AsyncMock(return_value=40012)

    app.include_router(router)
    client = TestClient(app)

    response = client.post("/session/start", json={
        "call_id": "test123",
        "speaker": "agent",
        "callback_url": "http://pbx:8767/transcript",
        "sample_rate": 16000,
    })

    assert response.status_code == 200
    data = response.json()
    assert data["rtp_port"] == 40012
    assert data["status"] == "listening"


def test_session_start_passes_sample_rate_to_manager(mock_app_state):
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager
    mock_app_state.session_manager.create_session = AsyncMock(return_value=40012)

    app.include_router(router)
    client = TestClient(app)

    payload = {
        "call_id": "test123",
        "speaker": "agent",
        "callback_url": "http://pbx:8767/transcript",
        "sample_rate": 8000,
    }
    response = client.post("/session/start", json=payload)

    assert response.status_code == 200
    mock_app_state.session_manager.create_session.assert_awaited_once_with(
        call_id="test123",
        speaker="agent",
        callback_url="http://pbx:8767/transcript",
        sample_rate=8000,
    )


def test_session_start_duplicate(mock_app_state):
    """POST /session/start rejects duplicate"""
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager

    mock_app_state.session_manager.create_session = AsyncMock(
        side_effect=ValueError("already exists")
    )

    app.include_router(router)
    client = TestClient(app)

    response = client.post("/session/start", json={
        "call_id": "test123",
        "speaker": "agent",
        "callback_url": "http://pbx:8767/transcript",
        "sample_rate": 16000,
    })

    assert response.status_code == 409


def test_session_start_no_ports(mock_app_state):
    """POST /session/start returns 503 when no ports available"""
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager

    mock_app_state.session_manager.create_session = AsyncMock(
        side_effect=RuntimeError("No ports available")
    )

    app.include_router(router)
    client = TestClient(app)

    response = client.post("/session/start", json={
        "call_id": "test123",
        "speaker": "agent",
        "callback_url": "http://pbx:8767/transcript",
        "sample_rate": 16000,
    })

    assert response.status_code == 503


def test_session_stop_success(mock_app_state):
    """POST /session/stop stops session"""
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager

    mock_app_state.session_manager.stop_session = AsyncMock(return_value=True)

    app.include_router(router)
    client = TestClient(app)

    response = client.post("/session/stop", json={
        "call_id": "test123",
        "speaker": "agent",
    })

    assert response.status_code == 200
    data = response.json()
    assert data["was_active"] is True


def test_session_stop_not_found(mock_app_state):
    """POST /session/stop returns was_active=false for unknown session"""
    from gipstt.api.routes import router
    from fastapi import FastAPI

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager

    mock_app_state.session_manager.stop_session = AsyncMock(return_value=False)

    app.include_router(router)
    client = TestClient(app)

    response = client.post("/session/stop", json={
        "call_id": "unknown",
        "speaker": "agent",
    })

    assert response.status_code == 200
    data = response.json()
    assert data["was_active"] is False


def test_list_sessions(mock_app_state):
    """GET /sessions returns active sessions"""
    from gipstt.api.routes import router
    from fastapi import FastAPI
    from datetime import datetime
    from gipstt.api.schemas import SessionInfo

    app = FastAPI()
    app.state.session_manager = mock_app_state.session_manager

    mock_sessions = [
        SessionInfo(
            call_id="call1",
            speaker="agent",
            rtp_port=40012,
            started_at=datetime(2026, 5, 8, 10, 0, 0),
            segments_sent=5,
            last_activity=datetime(2026, 5, 8, 10, 5, 0),
        ),
        SessionInfo(
            call_id="call1",
            speaker="caller",
            rtp_port=40014,
            started_at=datetime(2026, 5, 8, 10, 0, 0),
            segments_sent=3,
            last_activity=datetime(2026, 5, 8, 10, 5, 0),
        ),
    ]

    mock_app_state.session_manager.get_session_info.return_value = mock_sessions

    app.include_router(router)
    client = TestClient(app)

    response = client.get("/sessions")
    assert response.status_code == 200
    data = response.json()
    assert len(data["sessions"]) == 2
    assert data["sessions"][0]["call_id"] == "call1"
    assert data["sessions"][0]["speaker"] == "agent"
