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
    # 640 bytes = 320 samples of 16-bit PCM audio (slin16 format)
    payload = b"\x00\x01" * 320
    packet = header + payload

    rtp_header, audio_payload = parse_rtp_packet(packet)

    assert rtp_header.version == 2
    assert rtp_header.padding == False
    assert rtp_header.extension == False
    assert rtp_header.marker == False
    assert rtp_header.payload_type == 0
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
    csrc = struct.pack("!II", 111, 222)  # 2 CSRC IDs (8 bytes total)
    # 640 bytes = 320 samples of 16-bit PCM audio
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


def test_parse_rtp_with_padding():
    """Parse RTP packet with padding (P=1)"""
    # P=1, padding will be added at the end
    header = struct.pack(
        "!BBHII",
        0b10100000,  # V=2, P=1, X=0, CC=0
        0,
        300,
        3000,
        99999
    )
    # 640 bytes payload + 8 bytes padding (last byte = padding length)
    payload = b"\xaa\xbb" * 320
    padding = b"\x00" * 7 + b"\x08"  # 8 bytes of padding, last byte indicates length
    packet = header + payload + padding

    rtp_header, audio_payload = parse_rtp_packet(packet)

    assert rtp_header.padding == True
    assert len(audio_payload) == 640  # Padding removed


def test_reject_invalid_padding():
    """Reject packet with invalid padding length"""
    header = struct.pack("!BBHII", 0b10100000, 0, 1, 1, 1)  # P=1
    payload = b"\x00" * 10
    # Last byte claims 20 bytes of padding, but payload is only 10 bytes
    invalid_padding = payload[:-1] + b"\x14"
    with pytest.raises(ValueError, match="Invalid padding length"):
        parse_rtp_packet(header + invalid_padding)


def test_reject_extension_header():
    """Reject packets with extension header (X=1)"""
    header = struct.pack(
        "!BBHII",
        0b10010000,  # V=2, P=0, X=1, CC=0
        0,
        1,
        1,
        1
    )
    with pytest.raises(ValueError, match="extension headers.*not supported"):
        parse_rtp_packet(header + b"\x00" * 640)


def test_parse_marker_bit():
    """Parse RTP packet with marker bit set (M=1)"""
    header = struct.pack(
        "!BBHII",
        0b10000000,  # V=2, P=0, X=0, CC=0
        0b10000000,  # M=1, PT=0
        400,
        4000,
        11111
    )
    # 160 bytes = 80 samples of 16-bit PCM audio (10ms at 8kHz)
    payload = b"\x11\x22" * 80
    packet = header + payload

    rtp_header, audio_payload = parse_rtp_packet(packet)

    assert rtp_header.marker == True
    assert rtp_header.payload_type == 0
    assert len(audio_payload) == 160


def test_parse_payload_type():
    """Parse RTP packet with specific payload type"""
    header = struct.pack(
        "!BBHII",
        0b10000000,  # V=2, P=0, X=0, CC=0
        96,          # M=0, PT=96 (dynamic payload type)
        500,
        5000,
        22222
    )
    # 320 bytes = 160 samples of 16-bit PCM audio
    payload = b"\x33\x44" * 160
    packet = header + payload

    rtp_header, audio_payload = parse_rtp_packet(packet)

    assert rtp_header.payload_type == 96
    assert len(audio_payload) == 320


def test_parse_maximum_csrc_count():
    """Parse RTP packet with maximum CSRC count (CC=15)"""
    header = struct.pack(
        "!BBHII",
        0b10001111,  # V=2, P=0, X=0, CC=15 (maximum)
        0,
        600,
        6000,
        33333
    )
    # 15 CSRC identifiers = 60 bytes
    csrc = struct.pack("!15I", *range(1000, 1015))
    # 480 bytes = 240 samples of 16-bit PCM audio
    payload = b"\x55\x66" * 240
    packet = header + csrc + payload

    rtp_header, audio_payload = parse_rtp_packet(packet)

    assert rtp_header.csrc_count == 15
    assert len(audio_payload) == 480
