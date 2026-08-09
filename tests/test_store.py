import numpy as np
import pytest

from src.chunker import Chunk
from src.store import VectorStore


def test_vector_store_add_and_search(tmp_path):
    store = VectorStore(storage_dir=str(tmp_path))
    assert store.is_empty()

    chunks = [
        Chunk(chunk_id=0, page_number=1, text="Artificial Intelligence overview", doc_name="doc1.pdf"),
        Chunk(chunk_id=1, page_number=2, text="Database indexing techniques", doc_name="doc2.pdf"),
    ]
    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype="float32")

    store.add(chunks, vectors)
    assert not store.is_empty()
    assert len(store.chunks) == 2

    # Query vector close to AI overview
    query = np.array([0.9, 0.1, 0.0], dtype="float32")
    results = store.search(query, k=2)

    assert len(results) == 2
    assert results[0][0].text == "Artificial Intelligence overview"
    assert results[0][1] > 0.8


def test_vector_store_delete_document(tmp_path):
    store = VectorStore(storage_dir=str(tmp_path))

    chunks = [
        Chunk(chunk_id=0, page_number=1, text="AI intro", doc_name="doc1.pdf"),
        Chunk(chunk_id=1, page_number=1, text="DB intro", doc_name="doc2.pdf"),
    ]
    vectors = np.eye(2, dtype="float32")
    store.add(chunks, vectors)

    assert len(store.get_documents()) == 2
    removed = store.delete_document("doc1.pdf")
    assert removed == 1
    assert len(store.get_documents()) == 1
    assert store.get_documents()[0]["doc_name"] == "doc2.pdf"
