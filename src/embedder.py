import hashlib
import logging
from typing import List

import numpy as np
from openai import OpenAI

from src.config import settings

logger = logging.getLogger(__name__)
BATCH_SIZE = 100


def _hash_vector(text: str, dim: int = 1536) -> np.ndarray:
    vec = np.zeros(dim, dtype="float32")
    words = text.lower().split()
    if not words:
        return vec
    for word in words:
        h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
        idx = h % dim
        val = ((h >> 16) % 100) / 100.0 - 0.5
        vec[idx] += val
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


class Embedder:
    def __init__(self, model: str = None):
        self.model = model or settings.embedding_model
        self._client = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            settings.require_key()
            kwargs = {"api_key": settings.openai_api_key}
            if settings.openai_base_url:
                kwargs["base_url"] = settings.openai_base_url
            self._client = OpenAI(**kwargs)
        return self._client

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 1536), dtype="float32")
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            try:
                response = self.client.embeddings.create(model=self.model, input=batch)
                vectors.extend(item.embedding for item in response.data)
            except Exception as e:
                logger.warning(f"Embedding API call failed ({e}). Using offline hash embedding fallback for batch.")
                vectors.extend(_hash_vector(t) for t in batch)
        return np.asarray(vectors, dtype="float32")

    def encode_one(self, text: str) -> np.ndarray:
        try:
            response = self.client.embeddings.create(model=self.model, input=[text])
            return np.asarray(response.data[0].embedding, dtype="float32")
        except Exception as e:
            logger.warning(f"Embedding API call failed ({e}). Using offline hash embedding fallback.")
            return _hash_vector(text)


