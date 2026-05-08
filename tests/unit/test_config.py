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


def test_validation_error_on_invalid_sample_rate():
    """Config validation catches invalid values"""
    # This will be tested once we add validation in schemas
    pass
