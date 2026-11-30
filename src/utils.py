# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Shared logging, text normalization, and file I/O helpers."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import Any


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure root logging with stdout and optional file output.

    Args:
        level: Logging threshold level.
        log_file: Optional path for persistent log output.

    Returns:
        Configured root logger instance.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger()


def clean_text(text: str) -> str:
    """Normalize whitespace and strip non-printable control characters.

    Args:
        text: Raw input string.

    Returns:
        Cleaned text string.
    """
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
def tokenize(text: str) -> list[str]:
    """Tokenize text into lower-cased word tokens for BM25 indexing.

    Args:
        text: Input string.

    Returns:
        List of alphanumeric word tokens.
    """
    return re.findall(r"\w+", text.lower())


def save_json(data: Any, path: Path) -> None:
    """Serialize data as UTF-8 JSON to disk.

    Args:
        data: JSON-serializable object.
        path: Target file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    """Load UTF-8 (with optional BOM) JSON data from disk.

    Args:
        path: Source JSON file path.

    Returns:
        Parsed Python object.
    """
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
