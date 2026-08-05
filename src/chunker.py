from dataclasses import dataclass
from typing import List

from src.config import settings
from src.loader import Page


@dataclass
class Chunk:
    chunk_id: int
    page_number: int
    text: str


def chunk_pages(pages: List[Page], size: int = None, overlap: int = None) -> List[Chunk]:
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    chunks = []
    chunk_id = 0

    for page in pages:
        words = page.text.split(" ")
        buffer = ""
        for word in words:
            buffer = buffer + word + " "
            if len(buffer) >= size:
                chunks.append(Chunk(chunk_id, page.page_number, buffer.strip()))
                chunk_id += 1
                buffer = buffer[-overlap:] if overlap else ""
        if buffer.strip():
            chunks.append(Chunk(chunk_id, page.page_number, buffer.strip()))
            chunk_id += 1

    return chunks
