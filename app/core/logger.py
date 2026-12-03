"""
Structured logging for Orbit Dashcam.

Uses structlog for JSON/console structured logs with module-level loggers.
"""

from __future__ import annotations

import logging
import sys

import structlog

from app.core.config import get_config

_initialized = False


def setup_logging() -> None:
    """Configure structured logging based on app config."""
    global _initialized
    if _initialized:
        return

    config = get_config()
    log_level = getattr(logging, config.logging.level.upper(), logging.DEBUG)

    # Configure stdlib logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level,
    )

    # Choose renderer based on config
    if config.logging.format == "json":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    _initialized = True


def get_logger(module_name: str) -> structlog.BoundLogger:
    """
    Get a structured logger for a specific module.

    Usage:
        logger = get_logger(__name__)
        logger.info("Processing frame", frame_id=42, fps=15.3)
    """
    if not _initialized:
        setup_logging()
    return structlog.get_logger(module=module_name)
