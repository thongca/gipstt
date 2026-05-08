"""Logging setup utility with JSON formatter and rotation."""

import logging
import json
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gipstt.config import LoggingConfig


class JsonFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_data = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in (
                "name",
                "msg",
                "args",
                "created",
                "filename",
                "funcName",
                "levelname",
                "levelno",
                "lineno",
                "module",
                "msecs",
                "message",
                "pathname",
                "process",
                "processName",
                "relativeCreated",
                "thread",
                "threadName",
                "exc_info",
                "exc_text",
                "stack_info",
            ):
                log_data[key] = value

        return json.dumps(log_data)


def setup_logging(config: "LoggingConfig") -> None:
    """Configure root logger with file and console handlers.

    Args:
        config: Logging configuration with level, file path, rotation settings, and format.
    """
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.level))

    # Clear existing handlers
    root_logger.handlers.clear()

    # Create log directory if it doesn't exist
    log_path = Path(config.file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Choose formatter based on config
    if config.format == "json":
        formatter = JsonFormatter(datefmt="%Y-%m-%dT%H:%M:%S")
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    # File handler with rotation
    file_handler = RotatingFileHandler(
        filename=config.file,
        maxBytes=config.rotation.max_bytes,
        backupCount=config.rotation.backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(getattr(logging, config.level))
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # Console handler (always use text format for readability)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, config.level))
    if config.format == "json":
        # Use text format for console even when file uses JSON
        console_formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(console_formatter)
    else:
        console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Silence noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
