import struct
from dataclasses import dataclass


@dataclass
class RTPHeader:
    version: int
    padding: bool
    extension: bool
    csrc_count: int
    marker: bool
    payload_type: int
    sequence: int
    timestamp: int
    ssrc: int


def parse_rtp_packet(packet: bytes) -> tuple[RTPHeader, bytes]:
    """
    Parse RTP packet and return header + audio payload.

    RTP header format (RFC 3550):
     0                   1                   2                   3
     0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
    +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
    |V=2|P|X|  CC   |M|     PT      |       sequence number         |
    +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
    |                           timestamp                           |
    +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
    |           synchronization source (SSRC) identifier            |
    +=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+=+
    |            contributing source (CSRC) identifiers             |
    |                             ....                              |
    +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
    """
    if len(packet) < 12:
        raise ValueError(f"RTP packet too short: {len(packet)} bytes")

    # Parse fixed header (12 bytes)
    byte0, byte1, sequence, timestamp, ssrc = struct.unpack("!BBHII", packet[:12])

    version = (byte0 >> 6) & 0x03
    padding = bool((byte0 >> 5) & 0x01)
    extension = bool((byte0 >> 4) & 0x01)
    csrc_count = byte0 & 0x0F

    marker = bool((byte1 >> 7) & 0x01)
    payload_type = byte1 & 0x7F

    if version != 2:
        raise ValueError(f"RTP version must be 2, got {version}")

    # Extension headers are not supported
    if extension:
        raise ValueError("RTP extension headers (X=1) are not supported")

    # Skip CSRC identifiers (4 bytes each)
    header_size = 12 + (csrc_count * 4)

    if len(packet) < header_size:
        raise ValueError(f"Packet too short for {csrc_count} CSRC identifiers")

    header = RTPHeader(
        version=version,
        padding=padding,
        extension=extension,
        csrc_count=csrc_count,
        marker=marker,
        payload_type=payload_type,
        sequence=sequence,
        timestamp=timestamp,
        ssrc=ssrc,
    )

    payload = packet[header_size:]

    # Handle padding: if P=1, last byte indicates padding length (RFC 3550 Section 5.1)
    if padding:
        if len(payload) < 1:
            raise ValueError("Padding flag set but payload is empty")
        padding_length = payload[-1]
        if padding_length > len(payload):
            raise ValueError(f"Invalid padding length: {padding_length} > payload size {len(payload)}")
        # Remove padding bytes from the end
        payload = payload[:-padding_length]

    return header, payload
