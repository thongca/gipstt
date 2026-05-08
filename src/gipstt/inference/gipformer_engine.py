"""Gipformer ONNX inference engine with thread-safe recognizer pool."""

import queue
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import sherpa_onnx


@dataclass
class TranscriptResult:
    """Result from speech recognition inference."""

    text: str
    confidence: Optional[float]  # None in MVP
    duration_ms: int


class GipformerEngine:
    """
    Thread-safe Gipformer inference engine using recognizer pool.

    sherpa-onnx.OfflineRecognizer is not thread-safe, so we maintain a pool
    of recognizer instances (one per thread). Threads checkout a recognizer
    from the pool, perform inference, and return it.

    Attributes:
        _pool: Queue of available recognizer instances
        _num_recognizers: Total number of recognizers in pool
    """

    def __init__(
        self,
        encoder_path: str,
        decoder_path: str,
        joiner_path: str,
        tokens_path: str,
        num_recognizers: int = 4,
        sample_rate: int = 16000,
    ):
        """
        Initialize Gipformer engine with recognizer pool.

        Args:
            encoder_path: Path to encoder ONNX model
            decoder_path: Path to decoder ONNX model
            joiner_path: Path to joiner ONNX model
            tokens_path: Path to tokens.txt file
            num_recognizers: Number of recognizer instances in pool
            sample_rate: Audio sample rate in Hz (default 16000)
        """
        self._num_recognizers = num_recognizers
        self._sample_rate = sample_rate
        self._pool: queue.Queue = queue.Queue(maxsize=num_recognizers)

        # Create recognizer instances and add to pool
        for _ in range(num_recognizers):
            recognizer = self._create_recognizer(
                encoder_path, decoder_path, joiner_path, tokens_path, sample_rate
            )
            self._pool.put(recognizer)

    def _create_recognizer(
        self,
        encoder_path: str,
        decoder_path: str,
        joiner_path: str,
        tokens_path: str,
        sample_rate: int,
    ) -> sherpa_onnx.OfflineRecognizer:
        """
        Create a single recognizer instance.

        Args:
            encoder_path: Path to encoder ONNX model
            decoder_path: Path to decoder ONNX model
            joiner_path: Path to joiner ONNX model
            tokens_path: Path to tokens.txt file
            sample_rate: Audio sample rate in Hz

        Returns:
            Configured OfflineRecognizer instance
        """
        config = sherpa_onnx.OfflineRecognizerConfig(
            model_config=sherpa_onnx.OfflineModelConfig(
                transducer=sherpa_onnx.OfflineTransducerModelConfig(
                    encoder=encoder_path,
                    decoder=decoder_path,
                    joiner=joiner_path,
                ),
                tokens=tokens_path,
                sample_rate=sample_rate,
            )
        )
        return sherpa_onnx.OfflineRecognizer(config)

    def transcribe(self, audio: np.ndarray) -> TranscriptResult:
        """
        Transcribe audio to text using recognizer from pool.

        Thread-safe: blocks if all recognizers are in use, waits for one to
        become available.

        Args:
            audio: Audio samples (float32, mono, at sample_rate Hz)

        Returns:
            TranscriptResult with transcribed text and metadata

        Raises:
            Exception: If inference fails (recognizer still returned to pool)
        """
        start_time = time.perf_counter()

        # Checkout recognizer from pool (blocks if none available)
        recognizer = self._pool.get()

        try:
            # Create stream and process audio
            stream = recognizer.create_stream()
            stream.accept_waveform(self._sample_rate, audio)
            stream.input_finished()

            # Run inference
            recognizer.decode_stream(stream)

            # Get result
            result = stream.result
            text = result.text

            # Calculate duration
            end_time = time.perf_counter()
            duration_ms = int((end_time - start_time) * 1000)

            return TranscriptResult(
                text=text,
                confidence=None,  # MVP doesn't include confidence
                duration_ms=duration_ms,
            )

        finally:
            # Always return recognizer to pool, even on exception
            self._pool.put(recognizer)
