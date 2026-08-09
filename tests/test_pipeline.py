from unittest.mock import MagicMock
import numpy as np
import pytest

from src.loader import Page
from src.pipeline import RAGPipeline
from src.store import VectorStore


def test_pipeline_ingest_and_get_documents(tmp_path):
    store = VectorStore(storage_dir=str(tmp_path))
    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = np.array([[0.1, 0.2, 0.3]], dtype="float32")

    pipeline = RAGPipeline(embedder=mock_embedder, store=store)

    pages = [Page(page_number=1, text="Sample text page for testing pipeline ingestion", doc_name="sample.pdf")]
    count = pipeline.ingest_pages(pages)

    assert count >= 1
    docs = pipeline.get_documents()
    assert len(docs) == 1
    assert docs[0]["doc_name"] == "sample.pdf"
    assert docs[0]["chunk_count"] == count


def test_pipeline_delete_document(tmp_path):
    store = VectorStore(storage_dir=str(tmp_path))
    mock_embedder = MagicMock()
    mock_embedder.encode.return_value = np.array([[0.1, 0.2, 0.3]], dtype="float32")

    pipeline = RAGPipeline(embedder=mock_embedder, store=store)
    pages = [Page(page_number=1, text="Sample text", doc_name="to_delete.pdf")]
    pipeline.ingest_pages(pages)

    assert len(pipeline.get_documents()) == 1
    removed = pipeline.delete_document("to_delete.pdf")
    assert removed >= 1
    assert len(pipeline.get_documents()) == 0
