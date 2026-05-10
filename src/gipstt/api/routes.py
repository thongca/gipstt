"""FastAPI routes for session management."""

import logging
from fastapi import APIRouter, HTTPException, Request

from gipstt.api.schemas import (
    SessionStartRequest,
    SessionStartResponse,
    SessionStopRequest,
    SessionStopResponse,
    HealthResponse,
    SessionsResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/session/start", response_model=SessionStartResponse)
async def start_session(request: Request, body: SessionStartRequest):
    """
    Start a new transcription session.

    Allocates a UDP port and starts listening for RTP packets.
    """
    session_manager = request.app.state.session_manager

    try:
        rtp_port = await session_manager.create_session(
            call_id=body.call_id,
            speaker=body.speaker,
            callback_url=str(body.callback_url),
            sample_rate=body.sample_rate,
        )

        return SessionStartResponse(
            call_id=body.call_id,
            speaker=body.speaker,
            rtp_port=rtp_port,
            status="listening",
        )

    except ValueError as e:
        # Session already exists
        logger.warning(f"Duplicate session: {body.call_id} {body.speaker}")
        raise HTTPException(status_code=409, detail=str(e))

    except RuntimeError as e:
        # Port pool exhausted or max sessions reached
        logger.error(f"Cannot create session: {e}")
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/session/stop", response_model=SessionStopResponse)
async def stop_session(request: Request, body: SessionStopRequest):
    """
    Stop a transcription session.

    Idempotent - returns 200 even if session doesn't exist.
    """
    session_manager = request.app.state.session_manager

    was_active = await session_manager.stop_session(
        call_id=body.call_id,
        speaker=body.speaker,
    )

    return SessionStopResponse(
        call_id=body.call_id,
        speaker=body.speaker,
        status="stopped",
        was_active=was_active,
    )


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request):
    """Health check endpoint"""
    session_manager = request.app.state.session_manager
    port_pool = request.app.state.port_pool
    engine = request.app.state.engine

    return HealthResponse(
        status="ok",
        active_sessions=session_manager.active_count(),
        ports_in_use=session_manager.active_count(),
        ports_available=port_pool.available(),
        model_loaded=engine is not None,
    )


@router.get("/sessions", response_model=SessionsResponse)
async def list_sessions(request: Request):
    """List all active sessions"""
    session_manager = request.app.state.session_manager

    return SessionsResponse(
        sessions=session_manager.get_session_info()
    )
