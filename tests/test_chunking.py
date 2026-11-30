# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
"""Unit tests for configurable text chunking and PDF error handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import config
from src.ingestion import EmptyDocumentError, chunk_text, extract_pdf_chunks


def test_chunk_text_respects_configured_sizes() -> None:
    text = (
        "Soybean requires well-drained loamy soil. "
        "Optimal soil pH ranges between 6.0 and 6.8. "
        "Seed inoculation with Rhizobium improves nitrogen fixation. "
        "Balanced phosphorus fertilization supports strong root growth."
    )
    chunks = chunk_text(text, source="sample.pdf", chunk_size=90, overlap=20)

    assert len(chunks) > 1
    for idx, chunk in enumerate(chunks):
        assert len(chunk["text"]) <= 90
        assert chunk["source"] == "sample.pdf"
        assert chunk["chunk_id"] == idx


def test_chunk_text_uses_config_defaults_and_preserves_metadata() -> None:
    text = "A " * (config.CHUNK_SIZE + 50)
    chunks = chunk_text(text, source="guide.pdf", metadata={"page": 3})

    assert len(chunks) >= 2
    assert all(chunk["page"] == 3 for chunk in chunks)


# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
def test_chunk_text_empty_input_returns_empty_list() -> None:
    assert chunk_text("   \n\t  ", source="blank.pdf") == []


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-10, 0),
        (100, -1),
        (100, 100),
        (100, 120),
    ],
)
def test_chunk_text_invalid_parameters_raise_value_error(
    chunk_size: int,
    overlap: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_text("Valid agricultural sentence.", "doc.pdf", chunk_size=chunk_size, overlap=overlap)


def test_extract_pdf_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError):
        extract_pdf_chunks(missing)


def test_extract_pdf_empty_pages_raises_empty_document_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_pdf = tmp_path / "empty.pdf"
    dummy_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")

    class _FakePage:
        def extract_text(self) -> str:
            return "   "

    class _FakePDF:
        pages = [_FakePage()]

        def __enter__(self) -> _FakePDF:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("src.ingestion.pdfplumber.open", lambda _: _FakePDF())

    with pytest.raises(EmptyDocumentError):
        extract_pdf_chunks(dummy_pdf)
# QUICK DEMO VERSION - PROTOTYPE ONLY - NDA PROTECTED. Real ICAR Soybean Chatbot build not included due to NDA. All data is synthetic / public.
