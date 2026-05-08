import pytest
from pathlib import Path
import tempfile
import yaml
from gipstt.config import Settings


def test_load_config_from_yaml():
    """Config loads from YAML file with nested structure"""
    config_data = {
        "http": {"host": "127.0.0.1", "port": 9000},
        "rtp": {"port_range": [50000, 51000], "max_sessions": 5},
    }

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        settings = Settings(_config_file=config_path)
        assert settings.http.host == "127.0.0.1"
        assert settings.http.port == 9000
        assert settings.rtp.port_range == (50000, 51000)
        assert settings.rtp.max_sessions == 5
    finally:
        Path(config_path).unlink()


def test_env_override():
    """Environment variables override YAML config"""
    import os
    os.environ["GIPSTT_HTTP__PORT"] = "7777"

    config_data = {"http": {"port": 8090}}
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        settings = Settings(_config_file=config_path)
        assert settings.http.port == 7777
    finally:
        Path(config_path).unlink()
        del os.environ["GIPSTT_HTTP__PORT"]


def test_settings_instantiation_without_parameters():
    """Settings() can be instantiated without any parameters"""
    settings = Settings()
    assert settings.http.host == "0.0.0.0"
    assert settings.http.port == 8090
    assert settings.rtp.port_range == (40000, 41000)


def test_invalid_port_range_start_greater_than_end():
    """Validation catches port_range where start >= end"""
    config_data = {"rtp": {"port_range": [50000, 40000]}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError, match="port_range start must be < end"):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_port_range_below_minimum():
    """Validation catches port_range with ports below 1024"""
    config_data = {"rtp": {"port_range": [500, 1000]}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError, match="ports must be in range 1024-65535"):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_port_range_above_maximum():
    """Validation catches port_range with ports above 65535"""
    config_data = {"rtp": {"port_range": [50000, 70000]}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError, match="ports must be in range 1024-65535"):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_http_port_below_minimum():
    """Validation catches HTTP port below 1024"""
    config_data = {"http": {"port": 80}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_http_port_above_maximum():
    """Validation catches HTTP port above 65535"""
    config_data = {"http": {"port": 70000}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_max_sessions_below_minimum():
    """Validation catches max_sessions below 1"""
    config_data = {"rtp": {"max_sessions": 0}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_max_sessions_above_maximum():
    """Validation catches max_sessions above 100"""
    config_data = {"rtp": {"max_sessions": 150}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_vad_silence_threshold_below_minimum():
    """Validation catches silence_threshold_ms below 100"""
    config_data = {"vad": {"silence_threshold_ms": 50}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_vad_silence_threshold_above_maximum():
    """Validation catches silence_threshold_ms above 5000"""
    config_data = {"vad": {"silence_threshold_ms": 6000}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_vad_speech_prob_threshold_below_minimum():
    """Validation catches speech_prob_threshold below 0.0"""
    config_data = {"vad": {"speech_prob_threshold": -0.1}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_vad_speech_prob_threshold_above_maximum():
    """Validation catches speech_prob_threshold above 1.0"""
    config_data = {"vad": {"speech_prob_threshold": 1.5}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_inference_min_confidence_below_minimum():
    """Validation catches min_confidence below 0.0"""
    config_data = {"inference": {"min_confidence": -0.1}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_inference_min_confidence_above_maximum():
    """Validation catches min_confidence above 1.0"""
    config_data = {"inference": {"min_confidence": 1.5}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_callback_timeout_below_minimum():
    """Validation catches timeout_seconds below 0.5"""
    config_data = {"callback": {"timeout_seconds": 0.1}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_invalid_callback_timeout_above_maximum():
    """Validation catches timeout_seconds above 30.0"""
    config_data = {"callback": {"timeout_seconds": 35.0}}

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        with pytest.raises(ValueError):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_yaml_parsing_error():
    """YAML parsing errors are caught with clear error messages"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write("invalid: yaml: content:\n  - broken")
        config_path = f.name

    try:
        with pytest.raises(ValueError, match="Failed to parse YAML config file"):
            Settings(_config_file=config_path)
    finally:
        Path(config_path).unlink()


def test_sensitive_fields_not_exposed_in_repr():
    """Sensitive fields are not exposed in repr"""
    config_data = {
        "http": {"auth_token": "secret123"},
        "callback": {"signing_secret": "signing456"}
    }

    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        yaml.dump(config_data, f)
        config_path = f.name

    try:
        settings = Settings(_config_file=config_path)
        http_repr = repr(settings.http)
        callback_repr = repr(settings.callback)

        # Secrets should not appear in repr
        assert "secret123" not in http_repr
        assert "signing456" not in callback_repr

        # But values should still be accessible
        assert settings.http.auth_token.get_secret_value() == "secret123"
        assert settings.callback.signing_secret.get_secret_value() == "signing456"
    finally:
        Path(config_path).unlink()
