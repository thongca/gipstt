"""Pydantic request/response schemas for FastAPI endpoints."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, HttpUrl


class SessionStartRequest(BaseModel):
    """Request schema for starting a transcription session."""

    call_id: str = Field(..., description="Unique identifier for the call")
    speaker: Literal["agent", "caller"] = Field(..., description="Speaker type")
    callback_url: HttpUrl = Field(..., description="URL to send transcription results")
    sample_rate: Literal[8000, 16000] = Field(
        ..., description="Audio sample rate in Hz"
    )


class SessionStartResponse(BaseModel):
    """Response schema for session start."""

    call_id: str = Field(..., description="Unique identifier for the call")
    speaker: Literal["agent", "caller"] = Field(..., description="Speaker type")
    rtp_port: int = Field(..., ge=1024, le=65535, description="Allocated RTP port")
    status: str = Field(..., description="Session status")


class SessionStopRequest(BaseModel):
    """Request schema for stopping a transcription session."""

    call_id: str = Field(..., description="Unique identifier for the call")
    speaker: Literal["agent", "caller"] = Field(..., description="Speaker type")


class SessionStopResponse(BaseModel):
    """Response schema for session stop."""

    call_id: str = Field(..., description="Unique identifier for the call")
    speaker: Literal["agent", "caller"] = Field(..., description="Speaker type")
    status: str = Field(..., description="Stop operation status")
    was_active: bool = Field(..., description="Whether the session was active")


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str = Field(..., description="Overall health status")
    active_sessions: int = Field(..., ge=0, description="Number of active sessions")
    ports_in_use: int = Field(..., ge=0, description="Number of ports currently in use")
    ports_available: int = Field(..., ge=0, description="Number of available ports")
    model_loaded: bool = Field(..., description="Whether the STT model is loaded")


class SessionInfo(BaseModel):
    """Information about an active session."""

    call_id: str = Field(..., description="Unique identifier for the call")
    speaker: Literal["agent", "caller"] = Field(..., description="Speaker type")
    rtp_port: int = Field(..., ge=1024, le=65535, description="Allocated RTP port")
    started_at: datetime = Field(..., description="Session start timestamp")
    segments_sent: int = Field(..., ge=0, description="Number of segments sent")
    last_activity: datetime = Field(..., description="Last activity timestamp")


class SessionsResponse(BaseModel):
    """Response schema for listing all sessions."""

    sessions: list[SessionInfo] = Field(
        default_factory=list, description="List of active sessions"
    )
