"""Session manager for RTP sessions."""

import asyncio
import logging
from typing import Dict, Tuple, List
from concurrent.futures import ThreadPoolExecutor

from gipstt.session.rtp_session import RTPSession
from gipstt.session.port_pool import PortPool
from gipstt.inference.silero_vad import SileroVAD
from gipstt.inference.gipformer_engine import GipformerEngine
from gipstt.callback.client import CallbackClient
from gipstt.api.schemas import SessionInfo
from gipstt.config import Settings

logger = logging.getLogger(__name__)


class SessionManager:
    """
    Manages active RTP sessions.

    Maps (call_id, speaker) → RTPSession.
    """

    def __init__(
        self,
        port_pool: PortPool,
        vad: SileroVAD,
        engine: GipformerEngine,
        callback_client: CallbackClient,
        executor: ThreadPoolExecutor,
        config: Settings,
    ):
        self.port_pool = port_pool
        self.vad = vad
        self.engine = engine
        self.callback_client = callback_client
        self.executor = executor
        self.config = config

        self.sessions: Dict[Tuple[str, str], RTPSession] = {}

    async def create_session(
        self,
        call_id: str,
        speaker: str,
        callback_url: str,
        sample_rate: int,
    ) -> int:
        """
        Create new RTP session.

        Args:
            call_id: Call identifier
            speaker: "agent" or "caller"
            callback_url: Webhook URL for transcripts
            sample_rate: Audio sample rate in Hz

        Returns:
            Allocated RTP port

        Raises:
            ValueError: If session already exists
            RuntimeError: If max sessions reached or no ports available
        """
        key = (call_id, speaker)

        if key in self.sessions:
            raise ValueError(f"Session already exists: {call_id} {speaker}")

        if len(self.sessions) >= self.config.rtp.max_sessions:
            raise RuntimeError(
                f"Max sessions reached: {self.config.rtp.max_sessions}"
            )

        if sample_rate not in (8000, 16000):
            raise ValueError(
                f"Unsupported sample rate: {sample_rate}. Supported values: 8000, 16000"
            )

        # Allocate port
        rtp_port = self.port_pool.allocate()
        if rtp_port is None:
            raise RuntimeError("No ports available")

        try:
            # Create session
            loop = asyncio.get_event_loop()

            session = RTPSession(
                call_id=call_id,
                speaker=speaker,
                callback_url=callback_url,
                sample_rate=sample_rate,
                rtp_port=rtp_port,
                vad=self.vad,
                engine=self.engine,
                callback_client=self.callback_client,
                loop=loop,
                executor=self.executor,
                config=self.config,
            )

            await session.start(loop)
            self.sessions[key] = session
            logger.info(f"Session created: {call_id} {speaker} on port {rtp_port}")
            return rtp_port

        except Exception:
            # Release port on failure
            self.port_pool.release(rtp_port)
            raise

    async def stop_session(self, call_id: str, speaker: str) -> bool:
        """
        Stop RTP session.

        Args:
            call_id: Call identifier
            speaker: "agent" or "caller"

        Returns:
            True if session existed and was stopped, False if not found
        """
        key = (call_id, speaker)

        session = self.sessions.get(key)
        if not session:
            logger.info(f"Session not found (already stopped?): {call_id} {speaker}")
            return False

        # Stop session
        await session.stop()

        # Release port
        self.port_pool.release(session.rtp_port)

        # Remove from map
        del self.sessions[key]

        logger.info(f"Session stopped: {call_id} {speaker}")
        return True

    def get_session_info(self) -> List[SessionInfo]:
        """Get info for all active sessions"""
        return [
            SessionInfo(
                call_id=session.call_id,
                speaker=session.speaker,
                rtp_port=session.rtp_port,
                started_at=session.started_at,
                segments_sent=session.segments_sent,
                last_activity=session.last_activity,
            )
            for session in self.sessions.values()
        ]

    def active_count(self) -> int:
        """Return count of active sessions"""
        return len(self.sessions)
