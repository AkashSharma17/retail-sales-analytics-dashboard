"""Shared formatting, path, and timestamp helpers."""

from datetime import datetime
import logging
from pathlib import Path

from src.config import Config

_LOGGING_READY = False


def _configure_base_logging() -> None:
    """Attach console and file handlers once using Config formatting."""
    global _LOGGING_READY
    if _LOGGING_READY:
        return

    Config.create_directories()
    formatter = logging.Formatter(
        Config.LOG_FORMAT,
        datefmt=Config.LOG_DATE_FORMAT,
    )

    log_path = Path(Config.LOGS_DIR) / Config.LOG_FILE
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    _LOGGING_READY = True


def setup_logger(name: str = "pipeline") -> logging.Logger:
    """Return a configured logger that shares console and file handlers."""
    _configure_base_logging()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = True
    return logger


def setup_logging() -> None:
    """Compatibility helper for entry points expecting setup_logging()."""
    _configure_base_logging()


def format_currency(value: float | int) -> str:
    """Format an amount in PKR with compact suffixes."""
    sign = "-" if value < 0 else ""
    amount = abs(float(value))

    if amount >= 10_000_000:
        return f"{sign}Rs.{amount / 10_000_000:.1f}Cr"
    if amount >= 100_000:
        return f"{sign}Rs.{amount / 100_000:.1f}L"
    if amount >= 1_000:
        return f"{sign}Rs.{amount / 1_000:.0f}K"
    return f"{sign}Rs.{amount:.0f}"


def create_directory(path: str | Path) -> Path:
    """Create a directory if it does not exist."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_current_timestamp() -> str:
    """Return a compact timestamp for filenames."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
