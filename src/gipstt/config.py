from typing import Optional, Literal, Any
from pydantic import BaseModel, Field, field_validator, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict, PydanticBaseSettingsSource
import yaml
from pathlib import Path


class HttpConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8090, ge=1024, le=65535)
    auth_token: Optional[SecretStr] = Field(default=None, repr=False)


class RtpConfig(BaseModel):
    port_range: tuple[int, int] = (40000, 41000)
    max_sessions: int = Field(default=10, ge=1, le=100)

    @field_validator("port_range")
    @classmethod
    def validate_port_range(cls, v):
        if v[0] >= v[1]:
            raise ValueError("port_range start must be < end")
        if v[0] < 1024 or v[1] > 65535:
            raise ValueError("ports must be in range 1024-65535")
        return v


class VadConfig(BaseModel):
    silence_threshold_ms: int = Field(default=500, ge=100, le=5000)
    speech_prob_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_segment_ms: int = Field(default=200, ge=50, le=2000)


class InferenceConfig(BaseModel):
    thread_pool_size: int = Field(default=4, ge=1, le=16)
    max_buffer_seconds: int = Field(default=30, ge=5, le=120)
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)


class CallbackConfig(BaseModel):
    timeout_seconds: float = Field(default=2.0, ge=0.5, le=30.0)
    retries: int = Field(default=1, ge=0, le=5)
    signing_secret: Optional[SecretStr] = Field(default=None, repr=False)


class ModelConfig(BaseModel):
    hf_repo: str = "g-group-ai-lab/gipformer-65M-rnnt"
    cache_dir: str = "./models"
    num_threads: int = Field(default=1, ge=1, le=8)


class LoggingRotationConfig(BaseModel):
    max_bytes: int = Field(default=10485760, ge=1024)
    backup_count: int = Field(default=5, ge=0, le=50)


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    file: str = "./logs/stt.log"
    rotation: LoggingRotationConfig = LoggingRotationConfig()
    format: Literal["json", "text"] = "json"


class YamlConfigSettingsSource(PydanticBaseSettingsSource):
    """Custom settings source that loads from YAML file"""

    def __init__(self, settings_cls: type[BaseSettings], yaml_file: Optional[str] = None):
        super().__init__(settings_cls)
        self.yaml_data = {}

        if yaml_file:
            config_path = Path(yaml_file)
            if config_path.exists():
                try:
                    with open(config_path) as f:
                        self.yaml_data = yaml.safe_load(f) or {}
                except yaml.YAMLError as e:
                    raise ValueError(f"Failed to parse YAML config file '{yaml_file}': {e}")
                except Exception as e:
                    raise ValueError(f"Failed to read config file '{yaml_file}': {e}")
        else:
            # Try default config.yaml
            default_config = Path("config.yaml")
            if default_config.exists():
                try:
                    with open(default_config) as f:
                        self.yaml_data = yaml.safe_load(f) or {}
                except yaml.YAMLError as e:
                    raise ValueError(f"Failed to parse default YAML config file: {e}")
                except Exception as e:
                    raise ValueError(f"Failed to read default config file: {e}")

    def get_field_value(self, field_name: str, field_info: Any) -> tuple[Any, str, bool]:
        """Get value for a specific field"""
        if field_name in self.yaml_data:
            return self.yaml_data[field_name], field_name, False
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        """Return all YAML data"""
        return self.yaml_data


# Module-level storage for config file path during initialization
_current_config_file: Optional[str] = None


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GIPSTT_",
        env_nested_delimiter="__",
        case_sensitive=False,
    )

    http: HttpConfig = HttpConfig()
    rtp: RtpConfig = RtpConfig()
    vad: VadConfig = VadConfig()
    inference: InferenceConfig = InferenceConfig()
    callback: CallbackConfig = CallbackConfig()
    model: ModelConfig = ModelConfig()
    logging: LoggingConfig = LoggingConfig()

    def __init__(self, _config_file: Optional[str] = None, **kwargs):
        # Temporarily store config file in module variable for settings_customise_sources
        global _current_config_file
        _current_config_file = _config_file
        try:
            super().__init__(**kwargs)
        finally:
            # Clean up after initialization
            _current_config_file = None

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Customize settings sources priority: env > init > yaml > defaults"""
        # Get yaml file path from module-level variable
        global _current_config_file
        yaml_settings = YamlConfigSettingsSource(settings_cls, _current_config_file)

        # Priority order: env vars > init kwargs > yaml file > defaults
        return (env_settings, init_settings, yaml_settings)


def load_settings(config_file: str = "config.yaml") -> Settings:
    """Load settings from YAML file with env overrides"""
    return Settings(_config_file=config_file)
