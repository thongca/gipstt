import numpy as np
from typing import List


class AudioBuffer:
    """
    Audio buffer for accumulating RTP audio chunks.

    Maintains two buffers:
    1. Segment buffer: accumulates audio for the current speech segment
    2. VAD residue: accumulates samples to emit 512-sample windows for VAD
    """

    VAD_WINDOW_SIZE = 512  # Silero VAD requires 512 samples @ 16kHz

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._chunks: List[np.ndarray] = []
        self._vad_residue: np.ndarray = np.array([], dtype=np.float32)

    def append(self, chunk: np.ndarray) -> None:
        """
        Append audio chunk to segment buffer.

        Args:
            chunk: float32 audio samples, normalized [-1, 1]
        """
        if chunk.dtype != np.float32:
            raise ValueError(f"Expected float32, got {chunk.dtype}")
        self._chunks.append(chunk)

    def add_for_vad(self, chunk: np.ndarray) -> List[np.ndarray]:
        """
        Add chunk to VAD residue and emit 512-sample windows.

        Also appends to segment buffer.

        Args:
            chunk: float32 audio samples

        Returns:
            List of 512-sample windows ready for VAD processing
        """
        self.append(chunk)

        # Accumulate in residue
        self._vad_residue = np.concatenate([self._vad_residue, chunk])

        # Emit 512-sample windows
        windows = []
        while len(self._vad_residue) >= self.VAD_WINDOW_SIZE:
            window = self._vad_residue[:self.VAD_WINDOW_SIZE]
            windows.append(window)
            self._vad_residue = self._vad_residue[self.VAD_WINDOW_SIZE:]

        return windows

    def get_segment(self, trim_trailing_frames: int = 0) -> np.ndarray:
        """
        Get accumulated audio as contiguous array.

        Args:
            trim_trailing_frames: Number of 512-sample frames to trim from end

        Returns:
            Concatenated float32 array
        """
        if not self._chunks:
            return np.array([], dtype=np.float32)

        segment = np.concatenate(self._chunks)

        if trim_trailing_frames > 0:
            trim_samples = trim_trailing_frames * self.VAD_WINDOW_SIZE
            if len(segment) > trim_samples:
                segment = segment[:-trim_samples]

        return segment

    def clear(self) -> None:
        """Clear segment buffer (does not clear VAD residue)"""
        self._chunks.clear()

    def duration_ms(self) -> float:
        """Return duration of buffered audio in milliseconds"""
        if not self._chunks:
            return 0.0
        total_samples = sum(len(chunk) for chunk in self._chunks)
        return (total_samples / self.sample_rate) * 1000

    def reset_vad_residue(self) -> None:
        """Clear VAD residue (called when starting new segment)"""
        self._vad_residue = np.array([], dtype=np.float32)
