"""
Production Logging Utility for GitHub Issue Triage ML.
Provides structured text or JSON console logging with automatic secret redaction.
"""
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Optional
from config.settings import redact_secrets, settings


class SensitiveDataFilter(logging.Filter):
    """Logging filter that redacts GitHub tokens and authorization headers."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_secrets(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


class JsonFormatter(logging.Formatter):
    """Structured JSON log formatter for production container/cloud logging."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str, level: Optional[str] = None) -> logging.Logger:
    """
    Creates or retrieves a standardized logger with secret redaction.

    Args:
        name: Name of the module/component requesting the logger.
        level: Optional log level override (e.g., 'DEBUG', 'INFO').

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers if logger was already initialized
    if logger.handlers:
        return logger

    log_level_str = level or os.getenv("LOG_LEVEL", settings.LOG_LEVEL)
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    logger.setLevel(log_level)

    log_format = os.getenv("LOG_FORMAT", settings.LOG_FORMAT).strip().lower()
    if log_format == "json":
        formatter: logging.Formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    console_handler.addFilter(SensitiveDataFilter())
    logger.addHandler(console_handler)

    return logger
