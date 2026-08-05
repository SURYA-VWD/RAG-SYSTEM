import math
from typing import List, Tuple

import numpy as np

from src.chunker import Chunk


class VectorStore:
    def __init__(self):
        self.chunks: List[Chunk] = []
        self.vectors: np.ndarray = None

    def add(self, chunks: List[Chunk], vectors: np.ndarray) -> None:
        self.chunks = chunks
        self.vectors = vectors

    def is_empty(self) -> bool:
        return self.vectors is None or len(self.chunks) == 0

    def search(self, query_vector: np.ndarray, k: int) -> List[Tuple[Chunk, float]]:
        scores = []
        for i in range(len(self.chunks)):
            row = self.vectors[i]
            dot = 0.0
            norm_a = 0.0
            norm_b = 0.0
            for j in range(len(row)):
                dot += row[j] * query_vector[j]
                norm_a += row[j] * row[j]
                norm_b += query_vector[j] * query_vector[j]
            score = dot / (math.sqrt(norm_a) * math.sqrt(norm_b))
            scores.append((self.chunks[i], float(score)))

        scores.sort(key=lambda pair: pair[1], reverse=True)
        return scores[:k]
