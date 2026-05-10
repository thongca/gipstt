import pytest
import threading
import time
from unittest.mock import Mock, MagicMock, patch
import numpy as np
from gipstt.inference.gipformer_engine import GipformerEngine, TranscriptResult


@pytest.fixture
def mock_recognizer():
    """Create a mock sherpa-onnx recognizer"""
    recognizer = Mock()
    stream = Mock()

    # Mock stream methods
    stream.accept_waveform.return_value = None
    stream.input_finished.return_value = None

    # Mock recognizer methods
    recognizer.create_stream.return_value = stream
    recognizer.decode_stream.return_value = None
    recognizer.is_ready.return_value = True

    # Mock result
    result = Mock()
    result.text = "test transcription"
    stream.result = result

    return recognizer


@pytest.fixture
def mock_recognizer_config():
    """Create a mock recognizer config"""
    config = Mock()
    config.model_config.transducer.encoder = "encoder.onnx"
    config.model_config.transducer.decoder = "decoder.onnx"
    config.model_config.transducer.joiner = "joiner.onnx"
    config.model_config.tokens = "tokens.txt"
    return config


def test_engine_initialization_creates_pool():
    """Engine initializes with N recognizer instances in pool"""
    with patch('gipstt.inference.gipformer_engine.sherpa_onnx') as mock_sherpa:
        mock_recognizer = Mock()
        mock_sherpa.OfflineRecognizer.from_transducer.return_value = mock_recognizer

        engine = GipformerEngine(
            encoder_path="encoder.onnx",
            decoder_path="decoder.onnx",
            joiner_path="joiner.onnx",
            tokens_path="tokens.txt",
            num_recognizers=3
        )

        # Should create 3 recognizer instances
        assert mock_sherpa.OfflineRecognizer.from_transducer.call_count == 3
        # Pool should have 3 available recognizers
        assert engine._pool.qsize() == 3


def test_transcribe_returns_transcript_result():
    """transcribe() returns TranscriptResult with text and metadata"""
    with patch('gipstt.inference.gipformer_engine.sherpa_onnx') as mock_sherpa:
        # Setup mock recognizer
        mock_recognizer = Mock()
        mock_stream = Mock()
        mock_result = Mock()
        mock_result.text = "hello world"

        mock_stream.result = mock_result
        mock_recognizer.create_stream.return_value = mock_stream
        mock_recognizer.is_ready.return_value = True
        mock_sherpa.OfflineRecognizer.from_transducer.return_value = mock_recognizer

        engine = GipformerEngine(
            encoder_path="encoder.onnx",
            decoder_path="decoder.onnx",
            joiner_path="joiner.onnx",
            tokens_path="tokens.txt",
            num_recognizers=1
        )

        # Create test audio (1 second at 16kHz)
        audio = np.zeros(16000, dtype=np.float32)

        result = engine.transcribe(audio)

        # Verify result structure
        assert isinstance(result, TranscriptResult)
        assert result.text == "hello world"
        assert result.confidence is None  # MVP doesn't include confidence
        assert result.duration_ms >= 0  # Should measure duration (may be 0 for mocked calls)


def test_transcribe_thread_safety_concurrent_requests():
    """Multiple threads can transcribe concurrently using pool"""
    with patch('gipstt.inference.gipformer_engine.sherpa_onnx') as mock_sherpa:
        # Setup mock recognizer
        mock_recognizer = Mock()
        mock_stream = Mock()
        mock_result = Mock()
        mock_result.text = "concurrent test"

        mock_stream.result = mock_result
        mock_recognizer.create_stream.return_value = mock_stream
        mock_recognizer.is_ready.return_value = True
        mock_sherpa.OfflineRecognizer.from_transducer.return_value = mock_recognizer

        engine = GipformerEngine(
            encoder_path="encoder.onnx",
            decoder_path="decoder.onnx",
            joiner_path="joiner.onnx",
            tokens_path="tokens.txt",
            num_recognizers=3
        )

        results = []
        lock = threading.Lock()

        def transcribe_audio():
            audio = np.zeros(16000, dtype=np.float32)
            result = engine.transcribe(audio)
            with lock:
                results.append(result)

        # Create 5 threads (more than pool size to test queuing)
        threads = [threading.Thread(target=transcribe_audio) for _ in range(5)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # All threads should complete successfully
        assert len(results) == 5
        assert all(isinstance(r, TranscriptResult) for r in results)
        assert all(r.text == "concurrent test" for r in results)


def test_transcribe_returns_recognizer_to_pool_on_success():
    """Recognizer is returned to pool after successful transcription"""
    with patch('gipstt.inference.gipformer_engine.sherpa_onnx') as mock_sherpa:
        mock_recognizer = Mock()
        mock_stream = Mock()
        mock_result = Mock()
        mock_result.text = "test"

        mock_stream.result = mock_result
        mock_recognizer.create_stream.return_value = mock_stream
        mock_recognizer.is_ready.return_value = True
        mock_sherpa.OfflineRecognizer.from_transducer.return_value = mock_recognizer

        engine = GipformerEngine(
            encoder_path="encoder.onnx",
            decoder_path="decoder.onnx",
            joiner_path="joiner.onnx",
            tokens_path="tokens.txt",
            num_recognizers=2
        )

        # Pool should have 2 recognizers
        assert engine._pool.qsize() == 2

        audio = np.zeros(16000, dtype=np.float32)
        engine.transcribe(audio)

        # Pool should still have 2 recognizers (returned after use)
        assert engine._pool.qsize() == 2


def test_transcribe_returns_recognizer_to_pool_on_exception():
    """Recognizer is returned to pool even if transcription fails"""
    with patch('gipstt.inference.gipformer_engine.sherpa_onnx') as mock_sherpa:
        mock_recognizer = Mock()
        mock_stream = Mock()

        # Make accept_waveform raise an exception
        mock_stream.accept_waveform.side_effect = RuntimeError("Processing error")
        mock_recognizer.create_stream.return_value = mock_stream
        mock_sherpa.OfflineRecognizer.from_transducer.return_value = mock_recognizer

        engine = GipformerEngine(
            encoder_path="encoder.onnx",
            decoder_path="decoder.onnx",
            joiner_path="joiner.onnx",
            tokens_path="tokens.txt",
            num_recognizers=2
        )

        # Pool should have 2 recognizers
        assert engine._pool.qsize() == 2

        audio = np.zeros(16000, dtype=np.float32)

        # Transcription should raise exception
        with pytest.raises(RuntimeError, match="Processing error"):
            engine.transcribe(audio)

        # Pool should still have 2 recognizers (returned despite exception)
        assert engine._pool.qsize() == 2


def test_transcript_result_dataclass():
    """TranscriptResult contains expected fields"""
    result = TranscriptResult(
        text="hello world",
        confidence=None,
        duration_ms=1234
    )

    assert result.text == "hello world"
    assert result.confidence is None
    assert result.duration_ms == 1234
