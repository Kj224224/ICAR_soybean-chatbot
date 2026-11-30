# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""PDF extraction and configurable text chunking."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pdfplumber

from src import config
from src.utils import clean_text

logger = logging.getLogger(__name__)


class EmptyDocumentError(ValueError):
    """Raised when a PDF contains no pages or no extractable text."""


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
    metadata: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Split text into overlapping chunks aligned to sentence boundaries where possible.

    Args:
        text: Input text to split.
        source: Source filename or document identifier.
        chunk_size: Maximum character length of each chunk.
        overlap: Number of overlapping characters between consecutive chunks.
        metadata: Optional metadata fields merged into each chunk dictionary.

    Returns:
        List of chunk dictionaries containing text, source, chunk_id, and metadata.

    Raises:
        ValueError: If chunk_size is non-positive or overlap is invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[dict[str, Any]] = []
    start = 0
    chunk_id = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        piece = cleaned[start:end]

        # Snap to sentence or paragraph boundary only in the second half to avoid tiny chunks.
        if end < text_len:
            boundary = max(
                piece.rfind(". "),
                piece.rfind("\u0964 "),
                piece.rfind("\n"),
            )
            if boundary > chunk_size // 2:
                end = start + boundary + 1
                piece = cleaned[start:end]

        chunk_body = piece.strip()
        if chunk_body:
            record: dict[str, Any] = {
                "text": chunk_body,
                "source": source,
                "chunk_id": chunk_id,
            }
            if metadata:
                record.update(metadata)
            chunks.append(record)
            chunk_id += 1

        if end >= text_len:
            break

        # Ensure forward progress even if a boundary snap reduced the step size.
        start = max(start + 1, end - overlap)

    return chunks


# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
def extract_pdf_chunks(
    pdf_path: Path | str,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Extract and chunk text page-by-page from a PDF document.

    Args:
        pdf_path: Path to the target PDF file.
        chunk_size: Maximum character length of each chunk.
        overlap: Overlap in characters between consecutive chunks.

    Returns:
        List of chunk dictionaries extracted from the PDF.

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        EmptyDocumentError: If the PDF has no pages or no extractable text.
        RuntimeError: If reading or parsing the PDF fails.
    """
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    all_chunks: list[dict[str, Any]] = []
    try:
        with pdfplumber.open(path) as pdf:
            if not pdf.pages:
                raise EmptyDocumentError(f"PDF has no pages: {path.name}")

            logger.info("Reading PDF '%s' (%d pages)", path.name, len(pdf.pages))
            for page_idx, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = clean_text(raw_text)
                if not cleaned:
                    continue
                page_chunks = chunk_text(
                    text=cleaned,
                    source=path.name,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    metadata={"page": page_idx},
                )
                all_chunks.extend(page_chunks)
    except EmptyDocumentError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Failed to parse PDF '{path.name}': {exc}") from exc

    if not all_chunks:
        raise EmptyDocumentError(f"PDF contains no extractable text: {path.name}")

    logger.info("Extracted %d chunks from '%s'", len(all_chunks), path.name)
    return all_chunks


def load_documents(
    docs_dir: Path | str = config.DOCS_DIR,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Load and chunk all PDF documents inside a directory.

    Args:
        docs_dir: Directory containing PDF files.
        chunk_size: Maximum character length per chunk.
        overlap: Character overlap between consecutive chunks.

    Returns:
        Combined list of chunk dictionaries across all valid PDFs.
    """
    directory = Path(docs_dir)
    if not directory.exists():
        logger.warning("Documents directory does not exist: %s", directory)
        return []

    pdf_files = sorted(directory.glob("**/*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in %s", directory)
        return []

    all_chunks: list[dict[str, Any]] = []
    for pdf_file in pdf_files:
        try:
            chunks = extract_pdf_chunks(
                pdf_file,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            all_chunks.extend(chunks)
        except EmptyDocumentError as exc:
            logger.warning("Skipping empty PDF: %s", exc)
        except Exception as exc:
            logger.error("Failed to ingest '%s': %s", pdf_file.name, exc)

    logger.info("Total chunks loaded: %d", len(all_chunks))
    return all_chunks
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
