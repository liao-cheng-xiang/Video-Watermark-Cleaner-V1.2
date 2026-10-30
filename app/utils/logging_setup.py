"""日志初始化：同时写控制台与文件（便于打包后排查问题）。"""

from __future__ import annotations

import logging
import sys
from datetime import datetime

from ..config import user_data_dir

_LOG_FILE = None
_READY = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """初始化根日志器，返回应用日志器。重复调用安全。"""
    global _LOG_FILE, _READY
    logger = logging.getLogger("vwc")
    if _READY:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"
    )

    # 控制台：打包成 windowed exe 后 stdout 可能为 None，需要判空
    if sys.stdout is not None:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    try:
        log_dir = user_data_dir() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        _LOG_FILE = log_dir / f"app_{datetime.now():%Y%m%d}.log"
        fh = logging.FileHandler(_LOG_FILE, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        _LOG_FILE = None

    _READY = True
    return logger


def log_file_path() -> str:
    return str(_LOG_FILE) if _LOG_FILE else "(未启用文件日志)"


def get_logger(name: str = "vwc") -> logging.Logger:
    return logging.getLogger(name if name.startswith("vwc") else f"vwc.{name}")
