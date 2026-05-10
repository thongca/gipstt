"""RTP session with VAD and inference pipeline."""

import asyncio
import logging
import time
import numpy as np
from typing import Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import resample_poly

from gipstt.utils.rtp import parse_rtp_packet
from gipstt.session.audio_buffer import AudioBuffer
from gipstt.inference.silero_vad import SileroVAD
from gipstt.inference.gipformer_engine import GipformerEngine
from gipstt.callback.client import CallbackClient, CallbackPayload
from gipstt.config import Settings

logger = logging.getLogger(__name__)


class RTPProtocol(asyncio.DatagramProtocol):
    """
    Asyncio datagram protocol for receiving RTP packets.

    Processes each packet: parse RTP → convert PCM → run VAD → trigger inference.
    Uses per-session inference_lock to ensure temporal ordering of transcripts.
    """

    def __init__(
        self,
        call_id: str,
        speaker: str,
        callback_url: str,
        sample_rate: int,
        vad: SileroVAD,
        engine: GipformerEngine,
        callback_client: CallbackClient,
        loop: asyncio.AbstractEventLoop,
        executor: ThreadPoolExecutor,
        config: Settings,
    ):
        """
        Initialize RTP protocol.

        Args:
            call_id: Unique call identifier
            speaker: Speaker identifier (agent/customer)
            callback_url: Webhook URL for callbacks
            sample_rate: Session audio sample rate in Hz
            vad: Silero VAD instance
            engine: Gipformer inference engine
            callback_client: HTTP callback client
            loop: Asyncio event loop
            executor: Thread pool executor for blocking inference
            config: Application settings
        """
        self.call_id = call_id
        self.speaker = speaker
        self.callback_url = callback_url

        if sample_rate not in (8000, 16000):
            raise ValueError(
                f"Unsupported input sample rate: {sample_rate}. Supported sample rates: 8000, 16000"
            )

        self.input_sample_rate = sample_rate
        self.target_sample_rate = 16000
        self._resample_overlap_samples = 20 if sample_rate == 8000 else 0
        self._resample_tail = np.empty(0, dtype=np.float32)
        self.vad = vad
        self.engine = engine
        self.callback_client = callback_client
        self.loop = loop
        self.executor = executor
        self.config = config

        self.audio_buffer = AudioBuffer(sample_rate=self.target_sample_rate)
        self.session_start_time = time.monotonic()
        self.segments_sent = 0
        self.last_activity = datetime.now()
        self.stopping = False

        # Per-session inference lock (ensures temporal ordering)
        self.inference_lock = asyncio.Lock()

        self.transport: Optional[asyncio.DatagramTransport] = None

    def connection_made(self, transport):
        """Called when UDP socket is bound."""
        self.transport = transport
        logger.info(f"RTP session started: {self.call_id} {self.speaker}")

    def datagram_received(self, data: bytes, addr):
        """
        Process incoming RTP packet.

        Args:
            data: Raw UDP packet data
            addr: Source address tuple (host, port)
        """
        if self.stopping:
            return

        self.last_activity = datetime.now()

        try:
            # Parse RTP packet
            rtp_header, payload = parse_rtp_packet(data)

            # Convert PCM int16 → float32 normalized [-1, 1]
            audio_float32 = self._normalize_and_resample_payload(payload)

            # Add to buffer and get VAD windows (512 samples each)
            vad_windows = self.audio_buffer.add_for_vad(audio_float32)

            # Process each VAD window
            for window in vad_windows:
                vad_result = self.vad.process(window)

                if vad_result.silence_detected:
                    # Silence detected - trigger inference
                    self._on_silence_detected()

            # Check max buffer duration (force flush if exceeded)
            if self.audio_buffer.duration_ms() > self.config.inference.max_buffer_seconds * 1000:
                logger.warning(
                    f"Force flush: buffer exceeded {self.config.inference.max_buffer_seconds}s"
                )
                self._on_silence_detected()

        except Exception as e:
            logger.error(f"Error processing RTP packet: {e}", exc_info=True)

    def _normalize_and_resample_payload(self, payload: bytes) -> np.ndarray:
        """
        Convert PCM int16 payload to normalized float32 at target sample rate.

        Supported conversions:
        - input == target: pass-through
        - 8kHz -> 16kHz: polyphase upsampling
        """
        audio_int16 = np.frombuffer(payload, dtype=np.int16)
        audio = audio_int16.astype(np.float32) / np.float32(32768.0)
        audio = audio.astype(np.float32, copy=False)

        if self.input_sample_rate == self.target_sample_rate:
            return audio

        if self.input_sample_rate == 8000 and self.target_sample_rate == 16000:
            return self._resample_8k_to_16k(audio)

        raise ValueError(
            "Unsupported sample rate conversion: "
            f"{self.input_sample_rate} -> {self.target_sample_rate}"
        )

    def _resample_8k_to_16k(self, audio: np.ndarray) -> np.ndarray:
        """
        Stateful 8kHz -> 16kHz resample with short input tail overlap.

        Keeps enough prior samples to reduce packet boundary artifacts while
        still using scipy.signal.resample_poly for conversion.
        """
        if self._resample_tail.size:
            resample_input = np.concatenate((self._resample_tail, audio))
            resample_input = resample_input.astype(np.float32, copy=False)
            drop_samples = self._resample_tail.size * 2
        else:
            resample_input = audio.astype(np.float32, copy=False)
            drop_samples = 0

        resampled = resample_poly(resample_input, up=2, down=1).astype(np.float32, copy=False)
        if drop_samples:
            resampled = resampled[drop_samples:]

        if self._resample_overlap_samples:
            if resample_input.size > self._resample_overlap_samples:
                self._resample_tail = resample_input[
                    -self._resample_overlap_samples :
                ].astype(np.float32, copy=True)
            else:
                self._resample_tail = resample_input.astype(np.float32, copy=True)
        else:
            self._resample_tail = np.empty(0, dtype=np.float32)

        return resampled

    def _on_silence_detected(self):
        """
        Handle silence detection - submit segment for inference.

        Extracts audio segment, validates duration, and spawns async inference task.
        """
        # Get audio segment (trim last frame to remove trailing silence)
        segment = self.audio_buffer.get_segment(trim_trailing_frames=1)

        if len(segment) == 0:
            return

        # Check min duration
        duration_ms = (len(segment) / self.target_sample_rate) * 1000
        if duration_ms < self.config.vad.min_segment_ms:
            logger.debug(f"Skipping short segment: {duration_ms:.0f}ms")
            self.audio_buffer.clear()
            return

        # Calculate timestamps relative to session start
        end_time = time.monotonic()
        start_time = end_time - (duration_ms / 1000)
        start_ms = (start_time - self.session_start_time) * 1000
        end_ms = (end_time - self.session_start_time) * 1000

        # Clear buffer for next segment
        self.audio_buffer.clear()

        # Spawn inference task (serialized via lock)
        asyncio.create_task(
            self._process_segment(segment, start_ms, end_ms)
        )

    async def _process_segment(self, audio: np.ndarray, start_ms: float, end_ms: float):
        """
        Process audio segment: run inference and send callback.

        Uses inference_lock to ensure temporal ordering of transcripts.

        Args:
            audio: Audio samples (float32, mono, 16kHz)
            start_ms: Segment start time relative to session start
            end_ms: Segment end time relative to session start
        """
        async with self.inference_lock:
            try:
                # Run inference in executor (blocking operation)
                result = await self.loop.run_in_executor(
                    self.executor,
                    self.engine.transcribe,
                    audio,
                )

                # Check if we should send callback
                if not result.text:
                    logger.debug("Empty transcript, skipping callback")
                    return

                if result.confidence is not None and result.confidence < self.config.inference.min_confidence:
                    logger.debug(f"Low confidence {result.confidence:.2f}, skipping")
                    return

                # Send callback
                payload = CallbackPayload(
                    call_id=self.call_id,
                    speaker=self.speaker,
                    text=result.text,
                    start_ms=int(start_ms),
                    end_ms=int(end_ms),
                    confidence=result.confidence or 0.0,
                )

                await self.callback_client.send(payload)
                self.segments_sent += 1

                logger.info(
                    f"Transcript sent: {self.call_id} {self.speaker} "
                    f"[{start_ms:.0f}-{end_ms:.0f}ms] '{result.text}'"
                )

            except Exception as e:
                logger.error(
                    f"Error processing segment {self.call_id}: {e}",
                    exc_info=True,
                )

    def error_received(self, exc):
        """Called when protocol encounters an error."""
        logger.error(f"RTP protocol error: {exc}")

    def connection_lost(self, exc):
        """Called when connection is closed."""
        logger.info(f"RTP session closed: {self.call_id} {self.speaker}")


class RTPSession:
    """
    RTP session manager.

    Owns UDP socket and protocol instance. Manages session lifecycle.
    """

    def __init__(
        self,
        call_id: str,
        speaker: str,
        callback_url: str,
        sample_rate: int,
        rtp_port: int,
        vad: SileroVAD,
        engine: GipformerEngine,
        callback_client: CallbackClient,
        loop: asyncio.AbstractEventLoop,
        executor: ThreadPoolExecutor,
        config: Settings,
    ):
        """
        Initialize RTP session.

        Args:
            call_id: Unique call identifier
            speaker: Speaker identifier (agent/customer)
            callback_url: Webhook URL for callbacks
            sample_rate: Session audio sample rate in Hz
            rtp_port: UDP port to bind
            vad: Silero VAD instance
            engine: Gipformer inference engine
            callback_client: HTTP callback client
            loop: Asyncio event loop
            executor: Thread pool executor
            config: Application settings
        """
        self.call_id = call_id
        self.speaker = speaker
        self.rtp_port = rtp_port
        self.started_at = datetime.now()

        self.protocol = RTPProtocol(
            call_id=call_id,
            speaker=speaker,
            callback_url=callback_url,
            sample_rate=sample_rate,
            vad=vad,
            engine=engine,
            callback_client=callback_client,
            loop=loop,
            executor=executor,
            config=config,
        )

        self.transport: Optional[asyncio.DatagramTransport] = None

    async def start(self, loop: asyncio.AbstractEventLoop):
        """
        Bind UDP socket and start listening.

        Args:
            loop: Asyncio event loop
        """
        self.transport, _ = await loop.create_datagram_endpoint(
            lambda: self.protocol,
            local_addr=("0.0.0.0", self.rtp_port),
        )
        logger.info(f"RTP session listening on port {self.rtp_port}")

    async def stop(self):
        """
        Stop session and flush remaining audio.

        Processes any remaining buffered audio before closing.
        """
        self.protocol.stopping = True

        # Flush remaining audio if any
        if self.protocol.audio_buffer.duration_ms() > self.protocol.config.vad.min_segment_ms:
            segment = self.protocol.audio_buffer.get_segment()
            end_time = time.monotonic()
            duration_ms = (len(segment) / self.protocol.target_sample_rate) * 1000
            start_time = end_time - (duration_ms / 1000)
            start_ms = (start_time - self.protocol.session_start_time) * 1000
            end_ms = (end_time - self.protocol.session_start_time) * 1000

            # Submit final segment (with timeout)
            try:
                await asyncio.wait_for(
                    self.protocol._process_segment(segment, start_ms, end_ms),
                    timeout=3.0,
                )
            except asyncio.TimeoutError:
                logger.warning(f"Final segment flush timed out: {self.call_id}")

        # Close transport
        if self.transport:
            self.transport.close()

    @property
    def segments_sent(self) -> int:
        """Return number of segments sent."""
        return self.protocol.segments_sent

    @property
    def last_activity(self) -> datetime:
        """Return timestamp of last activity."""
        return self.protocol.last_activity
