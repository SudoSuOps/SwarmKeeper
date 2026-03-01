"""Tests for embedding providers."""

import pytest

from swarmkeeper import NumpyEmbedder, cosine_similarity


@pytest.fixture
def embedder():
    return NumpyEmbedder(dim=384)


class TestNumpyEmbedder:
    def test_embed_single(self, embedder):
        vec = embedder.embed_one("hello world")
        assert len(vec) == 384
        assert isinstance(vec[0], float)

    def test_embed_batch(self, embedder):
        vecs = embedder.embed(["hello", "world", "test"])
        assert len(vecs) == 3
        assert all(len(v) == 384 for v in vecs)

    def test_normalized(self, embedder):
        """Vectors should be unit-normalized."""
        import numpy as np
        vec = embedder.embed_one("test text")
        norm = np.linalg.norm(vec)
        assert abs(norm - 1.0) < 0.01

    def test_similar_texts_high_similarity(self, embedder):
        """Similar texts should have higher cosine similarity."""
        v1 = embedder.embed_one("the cat sat on the mat")
        v2 = embedder.embed_one("the cat sat on the rug")
        v3 = embedder.embed_one("quantum physics equations")

        sim_similar = cosine_similarity(v1, v2)
        sim_different = cosine_similarity(v1, v3)
        assert sim_similar > sim_different

    def test_identical_texts(self, embedder):
        """Identical texts should have similarity ~1.0."""
        v1 = embedder.embed_one("exact same text")
        v2 = embedder.embed_one("exact same text")
        assert cosine_similarity(v1, v2) > 0.99

    def test_empty_text(self, embedder):
        """Empty text should return zero vector without crashing."""
        vec = embedder.embed_one("")
        assert len(vec) == 384


class TestCosineSimilarity:
    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=0.01)

    def test_orthogonal_vectors(self):
        v1 = [1.0, 0.0, 0.0]
        v2 = [0.0, 1.0, 0.0]
        assert cosine_similarity(v1, v2) == pytest.approx(0.0, abs=0.01)

    def test_opposite_vectors(self):
        v1 = [1.0, 0.0]
        v2 = [-1.0, 0.0]
        assert cosine_similarity(v1, v2) == pytest.approx(-1.0, abs=0.01)

    def test_zero_vector(self):
        v1 = [0.0, 0.0, 0.0]
        v2 = [1.0, 0.0, 0.0]
        assert cosine_similarity(v1, v2) == 0.0
