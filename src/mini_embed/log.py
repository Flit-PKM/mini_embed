from __future__ import annotations

import logging
import sys
from pathlib import Path

LOGGER_NAME = "mini_embed"
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"
_NOISY = ("datasets", "huggingface_hub", "urllib3", "filelock", "fsspec")


def get_logger(name: str | None = None) -> logging.Logger:
    if name:
        return logging.getLogger(f"{LOGGER_NAME}.{name}")
    return logging.getLogger(LOGGER_NAME)


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    logger = get_logger()
    logger.handlers.clear()
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.info("logging to %s", log_file)

    for name in _NOISY:
        logging.getLogger(name).setLevel(logging.WARNING)


def ensure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    if not get_logger().handlers:
        setup_logging(level=level, log_file=log_file)


def log_progress(
    logger: logging.Logger, done: int, total: int | None, every: int, msg: str
) -> None:
    if done <= 0:
        return
    if done == 1 or done % every == 0 or (total is not None and done >= total):
        if total:
            logger.info("%s %s/%s", msg, done, total)
        else:
            logger.info("%s %s", msg, done)
