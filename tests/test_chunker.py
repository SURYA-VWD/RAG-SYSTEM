from src.chunker import chunk_pages
from src.loader import Page


def test_chunker_returns_multiple_chunks():
    pages = [Page(page_number=1, text="word " * 500)]
    chunks = chunk_pages(pages, size=200, overlap=50)
    assert len(chunks) > 1
    assert all(c.page_number == 1 for c in chunks)


def test_chunker_preserves_metadata():
    pages = [Page(page_number=2, text="Artificial Intelligence is transforming business operations globally.", doc_name="report.pdf")]
    chunks = chunk_pages(pages, size=100, overlap=10)
    assert len(chunks) >= 1
    assert chunks[0].doc_name == "report.pdf"
    assert chunks[0].page_number == 2


