"""
AI Medical Imaging - Logging Utility
======================================
Centralized logging setup with file rotation, colored output,
and structured log formatting.
"""

import os
import sys
import logging
from pathlib import Path
from logging.handlers import RotatingFileHandler
from datetime import datetime


def setup_logger(name: str, log_file: str = None, level: int = logging.INFO) -> logging.Logger:
    """
    Create a configured logger with console and optional file output.

    Args:
        name: Logger name (usually module name)
        log_file: Path to log file (None for console only)
        level: Logging level

    Returns:
        Configured Logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    # Formatter
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler with color
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(ColoredFormatter(fmt._fmt))
    logger.addHandler(console_handler)

    # File handler (rotating)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,  # 10 MB
            backupCount=5,
            encoding="utf-8"
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


class ColoredFormatter(logging.Formatter):
    """Formatter that adds ANSI colors to log levels."""

    COLORS = {
        "DEBUG":    "\033[0;36m",   # Cyan
        "INFO":     "\033[0;32m",   # Green
        "WARNING":  "\033[0;33m",   # Yellow
        "ERROR":    "\033[0;31m",   # Red
        "CRITICAL": "\033[1;31m",   # Bold Red
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{color}{record.levelname:<8}{self.RESET}"
        return super().format(record)


class PerformanceLogger:
    """
    Specialized logger for tracking benchmark performance metrics.
    Writes structured JSON-compatible entries for later analysis.
    """

    def __init__(self, log_file: str = "logs/performance.log"):
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger("performance", str(log_file))

    def log_benchmark(self, device: str, batch_size: int, inference_time: float,
                      memory_mb: float, throughput: float, **kwargs):
        """Log a benchmark result."""
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "device": device,
            "batch_size": batch_size,
            "inference_time_ms": round(inference_time * 1000, 4),
            "memory_mb": round(memory_mb, 2),
            "throughput_imgs_per_sec": round(throughput, 2),
            **kwargs
        }
        self.logger.info(f"BENCHMARK: {entry}")
        return entry

    def log_training(self, epoch: int, train_loss: float, val_loss: float,
                     train_acc: float, val_acc: float, lr: float):
        """Log training epoch results."""
        self.logger.info(
            f"TRAINING epoch={epoch} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} train_acc={train_acc:.4f} "
            f"val_acc={val_acc:.4f} lr={lr:.6f}"
        )

    def log_inference(self, image_path: str, predicted_class: str,
                      confidence: float, inference_time_ms: float):
        """Log single image inference result."""
        self.logger.info(
            f"INFERENCE path={image_path} class={predicted_class} "
            f"confidence={confidence:.4f} time={inference_time_ms:.2f}ms"
        )


# Module-level default logger
_default_logger = None


def get_logger(name: str = "medical_imaging") -> logging.Logger:
    """Get or create the default logger."""
    global _default_logger
    if _default_logger is None:
        _default_logger = setup_logger(name, f"logs/{name}.log")
    return _default_logger


if __name__ == "__main__":
    log = setup_logger("test", "logs/test.log")
    log.debug("Debug message")
    log.info("Info message")
    log.warning("Warning message")
    log.error("Error message")

    perf = PerformanceLogger()
    perf.log_benchmark("cpu", 32, 0.45, 512.0, 71.2)
