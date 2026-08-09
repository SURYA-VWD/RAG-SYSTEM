from typing import List

import numpy as np
from openai import OpenAI

from src.config import settings

BATCH_SIZE = 100


class Embedder:
    def __init__(self, model: str = None):
        self.model = model or settings.embedding_model
        self._client = None

    @property
    def client(self) -> OpenAI:
        if self._client is None:
            settings.require_key()
            self._client = OpenAI(api_key=settings.openai_api_key)
        return self._client

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 1536), dtype="float32")
        vectors = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            response = self.client.embeddings.create(model=self.model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return np.asarray(vectors, dtype="float32")

    def encode_one(self, text: str) -> np.ndarray:
        response = self.client.embeddings.create(model=self.model, input=[text])
        return np.asarray(response.data[0].embedding, dtype="float32")

