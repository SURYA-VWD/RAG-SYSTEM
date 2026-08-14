from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from src.embedder import Embedder, _hash_vector

def test_hash_vector():
    vec = _hash_vector("hello world")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (1536,)
    assert vec.dtype == np.float32

def test_embedder_quota_fallback():
    embedder = Embedder()
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = Exception("429 insufficient_quota: You exceeded your current quota")
    
    with patch.object(Embedder, "client", new_callable=lambda: property(lambda self: mock_client)):
        vectors = embedder.encode(["hello world", "test chunk"])
        assert isinstance(vectors, np.ndarray)
        assert vectors.shape == (2, 1536)
        
        single_vec = embedder.encode_one("hello world")
        assert isinstance(single_vec, np.ndarray)
        assert single_vec.shape == (1536,)
