"""Generate RTP packets for testing."""

import struct
import numpy as np
from typing import List


def generate_sine_wave(
    frequency: float = 440.0,
    duration_ms: int = 1000,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
) -> np.ndarray:
    """
    Generate a sine wave audio signal.

    Args:
        frequency: Frequency in Hz (default: 440Hz = A4 note)
        duration_ms: Duration in milliseconds
        sample_rate: Sample rate in Hz
        amplitude: Amplitude (0.0 to 1.0)

    Returns:
        Audio samples as float32 array normalized to [-1, 1]
    """
    num_samples = int(sample_rate * duration_ms / 1000)
    t = np.linspace(0, duration_ms / 1000, num_samples, endpoint=False)
    audio = amplitude * np.sin(2 * np.pi * frequency * t)
    return audio.astype(np.float32)


def create_rtp_packet(
    payload: bytes,
    sequence: int,
    timestamp: int,
    ssrc: int = 12345,
    payload_type: int = 0,
    marker: bool = False,
) -> bytes:
    """
    Create an RTP packet with the given payload.

    Args:
        payload: Audio payload (PCM int16 bytes)
        sequence: RTP sequence number
        timestamp: RTP timestamp
        ssrc: Synchronization source identifier
        payload_type: RTP payload type (0 for PCMU)
        marker: Marker bit

    Returns:
        Complete RTP packet as bytes
    """
    # RTP header: V=2, P=0, X=0, CC=0
    byte0 = 0b10000000  # V=2, P=0, X=0, CC=0
    byte1 = payload_type & 0x7F
    if marker:
        byte1 |= 0x80  # Set marker bit

    header = struct.pack(
        "!BBHII",
        byte0,
        byte1,
        sequence & 0xFFFF,
        timestamp & 0xFFFFFFFF,
        ssrc & 0xFFFFFFFF,
    )

    return header + payload


def generate_rtp_packets(
    audio: np.ndarray,
    sample_rate: int = 16000,
    samples_per_packet: int = 320,
    ssrc: int = 12345,
    start_sequence: int = 1000,
    start_timestamp: int = 0,
) -> List[bytes]:
    """
    Generate RTP packets from audio samples.

    Args:
        audio: Audio samples as float32 array [-1, 1]
        sample_rate: Sample rate in Hz
        samples_per_packet: Number of samples per RTP packet (320 = 20ms at 16kHz)
        ssrc: Synchronization source identifier
        start_sequence: Starting sequence number
        start_timestamp: Starting timestamp

    Returns:
        List of RTP packets as bytes
    """
    # Convert float32 [-1, 1] to int16
    audio_int16 = (audio * 32767).astype(np.int16)

    packets = []
    sequence = start_sequence
    timestamp = start_timestamp

    # Split audio into chunks
    for i in range(0, len(audio_int16), samples_per_packet):
        chunk = audio_int16[i : i + samples_per_packet]

        # Pad last chunk if needed
        if len(chunk) < samples_per_packet:
            chunk = np.pad(chunk, (0, samples_per_packet - len(chunk)), mode="constant")

        # Convert to bytes
        payload = chunk.tobytes()

        # Create RTP packet
        packet = create_rtp_packet(
            payload=payload,
            sequence=sequence,
            timestamp=timestamp,
            ssrc=ssrc,
        )

        packets.append(packet)

        sequence += 1
        timestamp += samples_per_packet

    return packets


def generate_silence_rtp_packets(
    duration_ms: int = 1000,
    sample_rate: int = 16000,
    samples_per_packet: int = 320,
    ssrc: int = 12345,
    start_sequence: int = 1000,
    start_timestamp: int = 0,
) -> List[bytes]:
    """
    Generate RTP packets containing silence (zeros).

    Args:
        duration_ms: Duration in milliseconds
        sample_rate: Sample rate in Hz
        samples_per_packet: Number of samples per RTP packet
        ssrc: Synchronization source identifier
        start_sequence: Starting sequence number
        start_timestamp: Starting timestamp

    Returns:
        List of RTP packets as bytes
    """
    num_samples = int(sample_rate * duration_ms / 1000)
    silence = np.zeros(num_samples, dtype=np.float32)

    return generate_rtp_packets(
        audio=silence,
        sample_rate=sample_rate,
        samples_per_packet=samples_per_packet,
        ssrc=ssrc,
        start_sequence=start_sequence,
        start_timestamp=start_timestamp,
    )
