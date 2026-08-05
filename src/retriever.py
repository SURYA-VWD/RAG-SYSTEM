from typing import List, Tuple

from src.chunker import Chunk
from src.config import settings
from src.embedder import Embedder
from src.store import VectorStore


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(self, question: str, k: int = None) -> List[Tuple[Chunk, float]]:
        k = k or settings.top_k
        query_vector = self.embedder.encode_one(question)
        results = self.store.search(query_vector, k)
        return results

    def format_context(self, results: List[Tuple[Chunk, float]]) -> str:
        blocks = []
        for chunk, score in results:
            blocks.append(f"[page {chunk.page_number}] {chunk.text}")
        return "\n\n".join(blocks)
