import re
from dataclasses import dataclass
from typing import List, Optional

from src.config import settings
from src.loader import Page


@dataclass
class Chunk:
    chunk_id: int
    page_number: int
    text: str
    doc_name: str = "document.pdf"
    char_count: int = 0

    def __post_init__(self):
        if not self.char_count:
            self.char_count = len(self.text)


def _split_text_by_separators(text: str, separators: List[str]) -> List[str]:
    if not separators:
        return [text]
    sep = separators[0]
    sub_seps = separators[1:]
    if sep:
        parts = text.split(sep)
    else:
        parts = list(text)

    final_parts = []
    for p in parts:
        if p.strip():
            if sub_seps and len(p) > settings.chunk_size:
                final_parts.extend(_split_text_by_separators(p, sub_seps))
            else:
                final_parts.append(p)
    return final_parts


def chunk_pages(
    pages: List[Page], size: Optional[int] = None, overlap: Optional[int] = None
) -> List[Chunk]:
    size = size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap

    chunks: List[Chunk] = []
    chunk_id = 0

    separators = ["\n\n", "\n", ". ", "? ", "! ", " "]

    for page in pages:
        text = page.text.strip()
        doc_name = getattr(page, "doc_name", "document.pdf")
        if not text:
            continue

        # Split text into logical fragments
        fragments = _split_text_by_separators(text, separators)
        current_chunk_words: List[str] = []
        current_len = 0

        for frag in fragments:
            frag_words = frag.split()
            frag_len = sum(len(w) + 1 for w in frag_words)

            if current_len + frag_len > size and current_chunk_words:
                chunk_text = " ".join(current_chunk_words).strip()
                if chunk_text:
                    chunks.append(
                        Chunk(
                            chunk_id=chunk_id,
                            page_number=page.page_number,
                            text=chunk_text,
                            doc_name=doc_name,
                        )
                    )
                    chunk_id += 1

                # Calculate word overlap safely
                overlap_words = []
                accum_overlap = 0
                for w in reversed(current_chunk_words):
                    overlap_words.insert(0, w)
                    accum_overlap += len(w) + 1
                    if accum_overlap >= overlap:
                        break

                current_chunk_words = overlap_words + frag_words
                current_len = sum(len(w) + 1 for w in current_chunk_words)
            else:
                current_chunk_words.extend(frag_words)
                current_len += frag_len

        if current_chunk_words:
            chunk_text = " ".join(current_chunk_words).strip()
            if chunk_text:
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        page_number=page.page_number,
                        text=chunk_text,
                        doc_name=doc_name,
                    )
                )
                chunk_id += 1

    return chunks

