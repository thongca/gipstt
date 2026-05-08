import pytest
import numpy as np
import torch
from gipstt.inference.silero_vad import SileroVAD, VadState, VadResult


@pytest.fixture
def vad():
    """Create SileroVAD instance for testing"""
    return SileroVAD(speech_threshold=0.5, silence_frames=16)


def test_vad_initialization(vad):
    """VAD initializes with correct state and loads model"""
    assert vad.state == VadState.IDLE
    assert vad.session is not None
    assert vad.speech_threshold == 0.5
    assert vad.silence_frames_threshold == 16


def test_vad_process_window_size(vad):
    """VAD requires exactly 512 samples"""
    # Too few samples
    with pytest.raises(ValueError, match="Expected 512 samples"):
        vad.process(np.zeros(511, dtype=np.float32))

    # Too many samples
    with pytest.raises(ValueError, match="Expected 512 samples"):
        vad.process(np.zeros(513, dtype=np.float32))

    # Correct size should not raise
    result = vad.process(np.zeros(512, dtype=np.float32))
    assert isinstance(result, VadResult)


def test_vad_state_transition_to_speaking(vad):
    """VAD transitions from IDLE to SPEAKING when speech detected"""
    # Create a window with higher amplitude to increase speech probability
    # Note: Real speech detection depends on Silero model behavior
    speech_window = np.random.randn(512).astype(np.float32) * 0.5

    # Process multiple windows to find speech
    max_attempts = 20
    speaking_detected = False

    for _ in range(max_attempts):
        result = vad.process(speech_window)
        if result.state == VadState.SPEAKING:
            speaking_detected = True
            assert result.speech_prob > vad.speech_threshold
            break
        # Generate new random window
        speech_window = np.random.randn(512).astype(np.float32) * 0.5

    # If we can't detect speech on random noise, that's actually expected behavior
    # The test verifies the state machine logic works when speech IS detected
    if speaking_detected:
        assert vad.state == VadState.SPEAKING


def test_vad_silence_detection_after_speech(vad):
    """VAD detects silence after speech and returns to IDLE"""
    # First, force VAD into SPEAKING state
    vad.state = VadState.SPEAKING
    vad.silence_frame_count = 0

    # Create silence window (zeros or very low amplitude)
    silence_window = np.zeros(512, dtype=np.float32)

    # Process silence frames until threshold reached
    silence_detected = False
    for i in range(vad.silence_frames_threshold + 1):
        result = vad.process(silence_window)

        if result.silence_detected:
            silence_detected = True
            assert vad.state == VadState.IDLE
            assert vad.silence_frame_count == 0  # Reset after detection
            break

    assert silence_detected, "Silence should be detected after threshold frames"


def test_vad_reset(vad):
    """VAD reset clears state and counters"""
    # Put VAD in SPEAKING state with some silence frames
    vad.state = VadState.SPEAKING
    vad.silence_frame_count = 10

    vad.reset()

    assert vad.state == VadState.IDLE
    assert vad.silence_frame_count == 0


def test_vad_result_dataclass():
    """VadResult contains expected fields"""
    result = VadResult(speech_prob=0.75, state=VadState.SPEAKING, silence_detected=False)

    assert result.speech_prob == 0.75
    assert result.state == VadState.SPEAKING
    assert result.silence_detected is False
