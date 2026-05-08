import pytest
import struct
from gipstt.utils.rtp import parse_rtp_packet, RTPHeader


def test_parse_valid_rtp_packet():
    """Parse RTP header and extract payload"""
    # RTP header: V=2, P=0, X=0, CC=0, M=0, PT=0, seq=100, ts=1000, ssrc=12345
    header = struct.pack(
        "!BBHII",
        0b10000000,  # V=2, P=0, X=0, CC=0
        0,           # M=0, PT=0
        100,         # sequence
        1000,        # timestamp
        12345        # SSRC
    )
    payload = b"\x00\x01" * 320  # 640 bytes (320 samples slin16)
    packet = header + payload

    rtp_header, audio_payload = parse_rtp_packet(packet)

    assert rtp_header.version == 2
    assert rtp_header.sequence == 100
    assert rtp_header.timestamp == 1000
    assert rtp_header.ssrc == 12345
    assert len(audio_payload) == 640


def test_parse_rtp_with_csrc():
    """Parse RTP packet with CSRC identifiers"""
    # CC=2 (2 CSRC identifiers)
    header = struct.pack(
        "!BBHII",
        0b10000010,  # V=2, CC=2
        0,
        200,
        2000,
        54321
    )
    csrc = struct.pack("!II", 111, 222)  # 2 CSRC IDs
    payload = b"\xff\xfe" * 320
    packet = header + csrc + payload

    rtp_header, audio_payload = parse_rtp_packet(packet)

    assert rtp_header.version == 2
    assert rtp_header.csrc_count == 2
    assert len(audio_payload) == 640


def test_reject_invalid_version():
    """Reject packets with version != 2"""
    header = struct.pack("!BBHII", 0b01000000, 0, 1, 1, 1)  # V=1
    with pytest.raises(ValueError, match="RTP version must be 2"):
        parse_rtp_packet(header + b"\x00" * 640)


def test_reject_too_short_packet():
    """Reject packets shorter than RTP header"""
    with pytest.raises(ValueError, match="too short"):
        parse_rtp_packet(b"\x00" * 10)
