from src.chunker import chunk_pages
from src.loader import Page


def test_chunker_returns_chunks():
    pages = [Page(page_number=1, text="word " * 500)]
    chunks = chunk_pages(pages, size=5000, overlap=20)
    assert len(chunks) > 1
    assert all(c.page_number == 1 for c in chunks)


