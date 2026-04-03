"""
utils/logger.py — Centralized logging setup for the entire system.
"""
import logging
import logging.handlers
import sys
from pathlib import Path


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger wired to both console and rotating file handler.

    Parameters
    ----------
    name : str
        Module name, typically passed as __name__.

    Returns
    -------
    logging.Logger
    """
    # Import here to avoid circular import at module level
    from config import LOG_CONFIG, LOG_DIR

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if called multiple times
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, LOG_CONFIG["level"], logging.INFO))

    formatter = logging.Formatter(
        fmt     = LOG_CONFIG["format"],
        datefmt = LOG_CONFIG["date_format"],
    )

    # ── Console handler ──────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.DEBUG)
    logger.addHandler(console_handler)

    # ── Rotating file handler ────────────────────────────────────
    log_path = Path(LOG_CONFIG["file"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        filename    = log_path,
        maxBytes    = LOG_CONFIG["max_bytes"],
        backupCount = LOG_CONFIG["backup_count"],
        encoding    = "utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)
    logger.addHandler(file_handler)

    return logger


# Module-level convenience logger
log = get_logger("fraud_system")
