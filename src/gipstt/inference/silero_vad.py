"""Silero VAD wrapper with state machine for speech/silence detection."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
import onnxruntime
import torch


class VadState(Enum):
    """VAD state machine states."""

    IDLE = "idle"
    SPEAKING = "speaking"


@dataclass
class VadResult:
    """Result from VAD processing."""

    speech_prob: float
    state: VadState
    silence_detected: bool


class SileroVAD:
    """
    Silero VAD wrapper with state machine for speech/silence detection.

    Processes 512-sample windows at 16kHz and maintains state:
    - IDLE: No speech detected
    - SPEAKING: Speech detected, accumulating silence frames

    Attributes:
        model: Silero VAD ONNX model session
        state: Current VAD state
        speech_threshold: Probability threshold for speech detection (default 0.5)
        silence_frames_threshold: Number of silence frames before triggering SILENCE_DETECTED
        silence_frame_count: Current count of consecutive silence frames
    """

    def __init__(
        self,
        speech_threshold: float = 0.5,
        silence_frames: int = 16,
        model_path: str = None,
    ):
        """
        Initialize Silero VAD.

        Args:
            speech_threshold: Probability threshold for speech detection (0.0-1.0)
            silence_frames: Number of consecutive silence frames to trigger silence detection
            model_path: Path to ONNX model file (if None, downloads from Silero)
        """
        self.speech_threshold = speech_threshold
        self.silence_frames_threshold = silence_frames
        self.state = VadState.IDLE
        self.silence_frame_count = 0

        # Load ONNX model
        if model_path is None:
            model_path = self._download_model()

        self.session = onnxruntime.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )

        # Initialize hidden states for the model
        self._reset_states()

    def _download_model(self) -> str:
        """Get path to bundled Silero VAD ONNX model."""
        # Try to find the bundled ONNX model without importing silero_vad
        import site
        import sys

        # Check in site-packages directories
        for site_dir in site.getsitepackages() + [site.getusersitepackages()]:
            if site_dir:
                model_path = Path(site_dir) / "silero_vad" / "data" / "silero_vad.onnx"
                if model_path.exists():
                    return str(model_path)

        # Fallback: download from GitHub releases
        cache_dir = Path.home() / ".cache" / "silero_vad"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "silero_vad.onnx"

        if not model_path.exists():
            # Download model from GitHub releases
            url = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
            torch.hub.download_url_to_file(url, str(model_path))

        return str(model_path)

    def _reset_states(self):
        """Reset ONNX model hidden states."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._sr = np.array(16000, dtype=np.int64)

    def process(self, audio_window: np.ndarray) -> VadResult:
        """
        Process a 512-sample audio window.

        Args:
            audio_window: Audio samples (512 samples, float32)

        Returns:
            VadResult with speech probability, current state, and silence detection flag

        Raises:
            ValueError: If audio_window is not exactly 512 samples
        """
        if len(audio_window) != 512:
            raise ValueError(f"Expected 512 samples, got {len(audio_window)}")

        # Prepare input for ONNX model
        audio_input = audio_window.astype(np.float32).reshape(1, -1)

        # Run inference
        ort_inputs = {
            "input": audio_input,
            "state": self._state,
            "sr": self._sr,
        }
        ort_outputs = self.session.run(None, ort_inputs)
        speech_prob = ort_outputs[0][0][0]

        # Update hidden state
        self._state = ort_outputs[1]

        silence_detected = False

        # State machine logic
        if self.state == VadState.IDLE:
            if speech_prob > self.speech_threshold:
                self.state = VadState.SPEAKING
                self.silence_frame_count = 0

        elif self.state == VadState.SPEAKING:
            if speech_prob <= self.speech_threshold:
                self.silence_frame_count += 1

                if self.silence_frame_count >= self.silence_frames_threshold:
                    silence_detected = True
                    self.state = VadState.IDLE
                    self.silence_frame_count = 0
            else:
                # Reset silence counter if speech detected again
                self.silence_frame_count = 0

        return VadResult(
            speech_prob=float(speech_prob),
            state=self.state,
            silence_detected=silence_detected,
        )

    def reset(self):
        """Reset VAD state and counters."""
        self.state = VadState.IDLE
        self.silence_frame_count = 0
        self._reset_states()
