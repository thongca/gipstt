"""Unit tests for SessionManager."""

import pytest
import asyncio
from datetime import datetime
from unittest.mock import Mock, AsyncMock, patch
from gipstt.session.manager import SessionManager


@pytest.mark.asyncio
async def test_create_session():
    """Create a new session"""
    mock_port_pool = Mock()
    mock_port_pool.allocate.return_value = 40012

    mock_vad = Mock()
    mock_engine = Mock()
    mock_callback = AsyncMock()
    mock_executor = Mock()
    mock_config = Mock(rtp=Mock(max_sessions=10))

    manager = SessionManager(
        port_pool=mock_port_pool,
        vad=mock_vad,
        engine=mock_engine,
        callback_client=mock_callback,
        executor=mock_executor,
        config=mock_config,
    )

    with patch("gipstt.session.manager.RTPSession") as MockSession:
        mock_session_instance = Mock()
        mock_session_instance.start = AsyncMock()
        MockSession.return_value = mock_session_instance

        port = await manager.create_session(
            call_id="test123",
            speaker="agent",
            callback_url="http://test",
            sample_rate=16000,
        )

        assert port == 40012
        assert ("test123", "agent") in manager.sessions


@pytest.mark.asyncio
async def test_create_duplicate_session():
    """Reject duplicate session"""
    mock_port_pool = Mock()
    mock_config = Mock(rtp=Mock(max_sessions=10))

    manager = SessionManager(
        port_pool=mock_port_pool,
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=mock_config,
    )

    # Add existing session
    manager.sessions[("test123", "agent")] = Mock()

    with pytest.raises(ValueError, match="already exists"):
        await manager.create_session(
            call_id="test123",
            speaker="agent",
            callback_url="http://test",
            sample_rate=16000,
        )


@pytest.mark.asyncio
async def test_create_session_passes_sample_rate_to_rtp_session():
    mock_port_pool = Mock()
    mock_port_pool.allocate.return_value = 40012
    mock_config = Mock(rtp=Mock(max_sessions=10))

    manager = SessionManager(
        port_pool=mock_port_pool,
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=mock_config,
    )

    with patch("gipstt.session.manager.RTPSession") as MockSession:
        session_obj = Mock()
        session_obj.start = AsyncMock()
        MockSession.return_value = session_obj

        await manager.create_session(
            call_id="test123",
            speaker="agent",
            callback_url="http://test",
            sample_rate=8000,
        )

        kwargs = MockSession.call_args.kwargs
        assert kwargs["sample_rate"] == 8000


@pytest.mark.asyncio
async def test_create_session_rejects_unsupported_sample_rate_before_port_allocation():
    mock_port_pool = Mock()
    mock_config = Mock(rtp=Mock(max_sessions=10))

    manager = SessionManager(
        port_pool=mock_port_pool,
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=mock_config,
    )

    with pytest.raises(ValueError, match="Unsupported sample rate"):
        await manager.create_session(
            call_id="test123",
            speaker="agent",
            callback_url="http://test",
            sample_rate=12000,
        )

    mock_port_pool.allocate.assert_not_called()


@pytest.mark.asyncio
async def test_create_session_releases_port_when_constructor_fails():
    mock_port_pool = Mock()
    mock_port_pool.allocate.return_value = 40012
    mock_config = Mock(rtp=Mock(max_sessions=10))

    manager = SessionManager(
        port_pool=mock_port_pool,
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=mock_config,
    )

    with patch("gipstt.session.manager.RTPSession", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            await manager.create_session(
                call_id="test123",
                speaker="agent",
                callback_url="http://test",
                sample_rate=8000,
            )

    mock_port_pool.release.assert_called_once_with(40012)


@pytest.mark.asyncio
async def test_stop_session():
    """Stop existing session"""
    mock_port_pool = Mock()
    mock_config = Mock()

    manager = SessionManager(
        port_pool=mock_port_pool,
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=mock_config,
    )

    # Add mock session
    mock_session = Mock()
    mock_session.stop = AsyncMock()
    mock_session.rtp_port = 40012
    manager.sessions[("test123", "agent")] = mock_session

    was_active = await manager.stop_session("test123", "agent")

    assert was_active is True
    assert ("test123", "agent") not in manager.sessions
    mock_port_pool.release.assert_called_once_with(40012)


@pytest.mark.asyncio
async def test_stop_nonexistent_session():
    """Stop nonexistent session returns False"""
    manager = SessionManager(
        port_pool=Mock(),
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=Mock(),
    )

    was_active = await manager.stop_session("unknown", "agent")
    assert was_active is False


def test_get_session_info():
    """Get info for all active sessions"""
    manager = SessionManager(
        port_pool=Mock(),
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=Mock(),
    )

    mock_session = Mock()
    mock_session.call_id = "test123"
    mock_session.speaker = "agent"
    mock_session.rtp_port = 40012
    mock_session.started_at = datetime(2026, 5, 8, 10, 0, 0)
    mock_session.segments_sent = 5
    mock_session.last_activity = datetime(2026, 5, 8, 10, 5, 0)

    manager.sessions[("test123", "agent")] = mock_session

    info_list = manager.get_session_info()
    assert len(info_list) == 1
    assert info_list[0].call_id == "test123"


def test_active_count():
    """Return count of active sessions"""
    manager = SessionManager(
        port_pool=Mock(),
        vad=Mock(),
        engine=Mock(),
        callback_client=AsyncMock(),
        executor=Mock(),
        config=Mock(),
    )

    assert manager.active_count() == 0

    # Add sessions
    manager.sessions[("call1", "agent")] = Mock()
    manager.sessions[("call1", "customer")] = Mock()

    assert manager.active_count() == 2
