from dataclasses import dataclass
from typing import List, Tuple

from src.chunker import Chunk, chunk_pages
from src.config import settings
from src.embedder import Embedder
from src.generator import generate_answer
from src.loader import load_pdf
from src.retriever import Retriever
from src.store import VectorStore


@dataclass
class Answer:
    text: str
    sources: List[Tuple[Chunk, float]]


class RAGPipeline:
    def __init__(self):
        self.embedder = Embedder()
        self.store = VectorStore()
        self.retriever = Retriever(self.store, self.embedder)
        self.chunk_count = 0

    def ingest_pdf(self, path: str) -> int:
        pages = load_pdf(path)
        chunks = chunk_pages(pages)
        vectors = self.embedder.encode([c.text for c in chunks])
        self.store.add(chunks, vectors)
        self.chunk_count = len(chunks)
        return self.chunk_count

    def ingest_pages(self, pages) -> int:
        chunks = chunk_pages(pages)
        vectors = self.embedder.encode([c.text for c in chunks])
        self.store.add(chunks, vectors)
        self.chunk_count = len(chunks)
        return self.chunk_count

    def ask(self, question: str, k: int = None) -> Answer:
        results = self.retriever.retrieve(question, k or settings.top_k)
        context = self.retriever.format_context(results)
        text = generate_answer(question, context)
        return Answer(text=text, sources=results)
