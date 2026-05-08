import pytest
import numpy as np
from gipstt.session.audio_buffer import AudioBuffer


def test_append_and_get_segment():
    """Append audio chunks and retrieve as contiguous array"""
    buffer = AudioBuffer(sample_rate=16000)

    chunk1 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    chunk2 = np.array([0.4, 0.5], dtype=np.float32)

    buffer.append(chunk1)
    buffer.append(chunk2)

    segment = buffer.get_segment()
    expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float32)
    np.testing.assert_array_equal(segment, expected)


def test_clear_buffer():
    """Clear buffer after getting segment"""
    buffer = AudioBuffer(sample_rate=16000)
    buffer.append(np.array([1.0, 2.0], dtype=np.float32))

    buffer.clear()

    segment = buffer.get_segment()
    assert len(segment) == 0


def test_duration_ms():
    """Calculate buffer duration in milliseconds"""
    buffer = AudioBuffer(sample_rate=16000)
    buffer.append(np.zeros(16000, dtype=np.float32))  # 1 second

    assert buffer.duration_ms() == 1000


def test_vad_residue():
    """VAD residue accumulates samples and emits 512-sample windows"""
    buffer = AudioBuffer(sample_rate=16000)

    # Add 320 samples (1 RTP packet)
    chunk1 = np.zeros(320, dtype=np.float32)
    windows = buffer.add_for_vad(chunk1)
    assert len(windows) == 0  # Not enough for 512-sample window

    # Add another 320 samples (total 640)
    chunk2 = np.ones(320, dtype=np.float32)
    windows = buffer.add_for_vad(chunk2)
    assert len(windows) == 1
    assert len(windows[0]) == 512

    # Residue should have 640 - 512 = 128 samples
    # Add 384 more → total 512 → emit 1 window
    chunk3 = np.full(384, 0.5, dtype=np.float32)
    windows = buffer.add_for_vad(chunk3)
    assert len(windows) == 1
    assert len(windows[0]) == 512


def test_trim_silence():
    """Trim trailing silence frames from segment"""
    buffer = AudioBuffer(sample_rate=16000)

    # 1000 samples speech + 512 samples silence
    speech = np.ones(1000, dtype=np.float32)
    silence = np.zeros(512, dtype=np.float32)
    buffer.append(speech)
    buffer.append(silence)

    segment = buffer.get_segment(trim_trailing_frames=1)
    # Should trim last 512 samples
    assert len(segment) == 1000
