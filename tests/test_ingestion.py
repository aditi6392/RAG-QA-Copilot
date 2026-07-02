"""
TC-ING-* — Ingestion pipeline unit tests.

Covers:
  TC-ING-01  load_text wraps string into a Document with correct metadata
  TC-ING-02  load_text sets source metadata
  TC-ING-03  load_file raises FileNotFoundError for missing path
  TC-ING-04  load_file raises ValueError for unsupported extension
  TC-ING-05  chunk_documents splits a long document into multiple chunks
  TC-ING-06  chunk_documents respects chunk_size
  TC-ING-07  chunk_documents tags each chunk with chunk_index metadata
  TC-ING-08  chunk_documents inherits source metadata from parent document
  TC-ING-09  chunk_documents returns empty list for empty input
  TC-ING-10  ingest_text calls store.add_documents and returns chunk count
  TC-ING-11  ingest_text returns 0 for empty/whitespace input
"""
from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document

from app.ingestion.loader import load_text, load_file
from app.ingestion.chunker import chunk_documents


# ===========================================================================
# TC-ING-01 … TC-ING-02  load_text
# ===========================================================================

class TestLoadText:

    def test_returns_single_document(self):
        """TC-ING-01: load_text wraps text into exactly one Document."""
        docs = load_text("Hello world, this is a test document.")
        assert len(docs) == 1
        assert isinstance(docs[0], Document)

    def test_sets_page_content(self):
        text = "The Valura platform supports SIP investments."
        docs = load_text(text)
        assert docs[0].page_content == text

    def test_default_source_metadata(self):
        """TC-ING-02: Default source metadata is 'inline'."""
        docs = load_text("Some content.")
        assert docs[0].metadata["source"] == "inline"

    def test_custom_source_metadata(self):
        docs = load_text("Some content.", source="valura_spec.pdf")
        assert docs[0].metadata["source"] == "valura_spec.pdf"


# ===========================================================================
# TC-ING-03 … TC-ING-04  load_file error handling
# ===========================================================================

class TestLoadFileErrors:

    def test_raises_file_not_found(self, tmp_path):
        """TC-ING-03: FileNotFoundError for a path that doesn't exist."""
        with pytest.raises(FileNotFoundError):
            load_file(tmp_path / "does_not_exist.pdf")

    def test_raises_value_error_for_unsupported_extension(self, tmp_path):
        """TC-ING-04: ValueError for unsupported file types like .xlsx."""
        bad_file = tmp_path / "spreadsheet.xlsx"
        bad_file.write_bytes(b"fake content")
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_file(bad_file)

    def test_loads_txt_file(self, tmp_path):
        """load_file loads a .txt file successfully."""
        txt_file = tmp_path / "test_doc.txt"
        txt_file.write_text("Valura SIP investment content.", encoding="utf-8")
        docs = load_file(txt_file)
        assert len(docs) >= 1
        assert any("Valura" in d.page_content for d in docs)

    def test_source_metadata_set_from_filename(self, tmp_path):
        txt_file = tmp_path / "valura_guide.txt"
        txt_file.write_text("Some test content here.", encoding="utf-8")
        docs = load_file(txt_file)
        assert docs[0].metadata["source"] == "valura_guide.txt"


# ===========================================================================
# TC-ING-05 … TC-ING-09  chunk_documents
# ===========================================================================

class TestChunkDocuments:

    def _make_doc(self, content: str, source: str = "test.txt") -> Document:
        return Document(page_content=content, metadata={"source": source})

    def test_splits_long_document(self):
        """TC-ING-05: A document longer than chunk_size is split into multiple chunks."""
        long_text = "Word " * 500  # ~2500 chars
        docs = [self._make_doc(long_text)]
        chunks = chunk_documents(docs, chunk_size=300, chunk_overlap=50)
        assert len(chunks) > 1

    def test_respects_chunk_size(self):
        """TC-ING-06: No chunk exceeds chunk_size by a meaningful margin."""
        long_text = "A" * 3000
        docs = [self._make_doc(long_text)]
        chunk_size = 500
        chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=50)
        for chunk in chunks:
            # Allow small overshoot from splitter boundary logic
            assert len(chunk.page_content) <= chunk_size + 100

    def test_tags_chunk_index(self):
        """TC-ING-07: Each chunk has a chunk_index metadata tag."""
        docs = [self._make_doc("Word " * 300)]
        chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=30)
        for i, chunk in enumerate(chunks):
            assert "chunk_index" in chunk.metadata
            assert chunk.metadata["chunk_index"] == i

    def test_inherits_source_metadata(self):
        """TC-ING-08: Chunks inherit the source metadata from their parent document."""
        docs = [self._make_doc("Word " * 300, source="valura_spec.pdf")]
        chunks = chunk_documents(docs, chunk_size=200, chunk_overlap=30)
        for chunk in chunks:
            assert chunk.metadata["source"] == "valura_spec.pdf"

    def test_empty_input_returns_empty(self):
        """TC-ING-09: Empty document list produces no chunks."""
        assert chunk_documents([]) == []

    def test_short_document_stays_single_chunk(self):
        """A document shorter than chunk_size is not split."""
        docs = [self._make_doc("Short document.")]
        chunks = chunk_documents(docs, chunk_size=1000, chunk_overlap=100)
        assert len(chunks) == 1


# ===========================================================================
# TC-ING-10 … TC-ING-11  ingest_text pipeline
# ===========================================================================

class TestIngestText:

    def test_returns_chunk_count(self):
        """TC-ING-10: ingest_text returns the number of chunks stored."""
        with patch("app.ingestion.ingest.get_vector_store") as mock_store_fn:
            store = MagicMock()
            mock_store_fn.return_value = store

            from app.ingestion.ingest import ingest_text
            count = ingest_text(
                "The Valura platform supports SIP and lump sum mutual fund investments " * 10,
                source="test_source",
                chunk_size=200,
                chunk_overlap=30,
            )

            assert count > 0
            store.add_documents.assert_called_once()

    def test_does_not_store_empty_text(self):
        """TC-ING-11: Ingesting whitespace-only text stores nothing and returns 0."""
        with patch("app.ingestion.ingest.get_vector_store") as mock_store_fn:
            store = MagicMock()
            mock_store_fn.return_value = store

            from app.ingestion.ingest import ingest_text
            # Whitespace produces a doc that chunks into an empty list
            count = ingest_text("   ", source="empty")

            assert count == 0
            store.add_documents.assert_not_called()
