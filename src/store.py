import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.chunker import Chunk
from src.config import settings


class VectorStore:
    def __init__(self, storage_dir: Optional[str] = None):
        self.storage_dir = storage_dir or settings.data_dir
        self.chunks: List[Chunk] = []
        self.vectors: Optional[np.ndarray] = None
        self._try_load()

    def is_empty(self) -> bool:
        return self.vectors is None or len(self.chunks) == 0

    def add(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) == 0:
            return
        vectors = np.asarray(vectors, dtype="float32")
        if self.vectors is None or len(self.chunks) == 0:
            self.chunks = list(chunks)
            self.vectors = vectors
        else:
            self.chunks.extend(chunks)
            self.vectors = np.vstack([self.vectors, vectors])
        self.save_to_disk()

    def search(
        self,
        query_vector: np.ndarray,
        k: int,
        filter_doc: Optional[str] = None,
    ) -> List[Tuple[Chunk, float]]:
        if self.is_empty():
            return []

        query = np.asarray(query_vector, dtype="float32").flatten()
        norm_query = np.linalg.norm(query)
        if norm_query == 0:
            return []

        norm_matrix = np.linalg.norm(self.vectors, axis=1)
        norm_matrix[norm_matrix == 0] = 1e-10

        # Vectorized cosine similarity
        similarities = np.dot(self.vectors, query) / (norm_matrix * norm_query)

        results: List[Tuple[Chunk, float]] = []
        for idx, score in enumerate(similarities):
            chunk = self.chunks[idx]
            if filter_doc and getattr(chunk, "doc_name", "") != filter_doc:
                continue
            results.append((chunk, float(score)))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def delete_document(self, doc_name: str) -> int:
        if self.is_empty():
            return 0

        keep_indices = [
            i for i, c in enumerate(self.chunks) if getattr(c, "doc_name", "") != doc_name
        ]
        removed_count = len(self.chunks) - len(keep_indices)

        if keep_indices:
            self.chunks = [self.chunks[i] for i in keep_indices]
            self.vectors = self.vectors[keep_indices]
        else:
            self.chunks = []
            self.vectors = None

        self.save_to_disk()
        return removed_count

    def get_documents(self) -> List[Dict]:
        doc_map: Dict[str, Dict] = {}
        for c in self.chunks:
            name = getattr(c, "doc_name", "document.pdf")
            if name not in doc_map:
                doc_map[name] = {"doc_name": name, "chunk_count": 0, "page_count": set()}
            doc_map[name]["chunk_count"] += 1
            doc_map[name]["page_count"].add(c.page_number)

        summary = []
        for name, info in doc_map.items():
            summary.append(
                {
                    "doc_name": name,
                    "chunk_count": info["chunk_count"],
                    "page_count": len(info["page_count"]),
                }
            )
        return summary

    def save_to_disk(self) -> None:
        try:
            target_dir = Path(self.storage_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            chunks_path = target_dir / "chunks.json"
            vectors_path = target_dir / "vectors.npy"

            chunk_data = [asdict(c) for c in self.chunks]
            chunks_path.write_text(json.dumps(chunk_data, indent=2))
            if self.vectors is not None:
                np.save(str(vectors_path), self.vectors)
        except Exception:
            pass  # Non-fatal if filesystem is read-only (e.g. Vercel transient container)

    def _try_load(self) -> None:
        try:
            target_dir = Path(self.storage_dir)
            chunks_path = target_dir / "chunks.json"
            vectors_path = target_dir / "vectors.npy"

            if chunks_path.exists() and vectors_path.exists():
                raw = json.loads(chunks_path.read_text())
                self.chunks = [
                    Chunk(
                        chunk_id=item["chunk_id"],
                        page_number=item["page_number"],
                        text=item["text"],
                        doc_name=item.get("doc_name", "document.pdf"),
                        char_count=item.get("char_count", len(item["text"])),
                    )
                    for item in raw
                ]
                self.vectors = np.load(str(vectors_path))
        except Exception:
            self.chunks = []
            self.vectors = None

