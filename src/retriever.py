from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from src.chunker import Chunk
from src.config import settings
from src.embedder import Embedder
from src.store import VectorStore


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder):
        self.store = store
        self.embedder = embedder

    def retrieve(
        self,
        question: str,
        k: Optional[int] = None,
        filter_doc: Optional[str] = None,
        use_hybrid: bool = True,
    ) -> List[Tuple[Chunk, float]]:
        k = k or settings.top_k
        if self.store.is_empty():
            return []

        # Dense Vector Search
        query_vector = self.embedder.encode_one(question)
        dense_results = self.store.search(query_vector, k=min(len(self.store.chunks), k * 3), filter_doc=filter_doc)

        if not use_hybrid or len(self.store.chunks) == 0:
            return dense_results[:k]

        # BM25 Keyword Search
        filtered_chunks = [
            c for c in self.store.chunks if not filter_doc or getattr(c, "doc_name", "") == filter_doc
        ]
        if not filtered_chunks:
            return []

        tokenized_corpus = [c.text.lower().split() for c in filtered_chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        tokenized_query = question.lower().split()
        bm25_scores = bm25.get_scores(tokenized_query)

        sparse_ranked_indices = sorted(
            range(len(filtered_chunks)), key=lambda i: bm25_scores[i], reverse=True
        )

        # Reciprocal Rank Fusion (RRF)
        rrf_scores: Dict[int, float] = {}
        c_param = 60.0

        # Dense ranks
        for rank, (chunk, _) in enumerate(dense_results):
            # Find chunk index in filtered_chunks
            try:
                idx = filtered_chunks.index(chunk)
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + settings.dense_weight * (1.0 / (c_param + rank + 1))
            except ValueError:
                pass

        # Sparse ranks
        for rank, idx in enumerate(sparse_ranked_indices[: k * 3]):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + settings.sparse_weight * (1.0 / (c_param + rank + 1))

        # Sort combined
        sorted_items = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)

        final_results = []
        for idx, score in sorted_items[:k]:
            final_results.append((filtered_chunks[idx], float(score)))

        return final_results

    def format_context(self, results: List[Tuple[Chunk, float]]) -> str:
        blocks = []
        for chunk, score in results:
            doc_info = f"Document: {chunk.doc_name}, Page: {chunk.page_number}" if hasattr(chunk, "doc_name") else f"Page: {chunk.page_number}"
            blocks.append(f"[{doc_info}]\n{chunk.text}")
        return "\n\n".join(blocks)

